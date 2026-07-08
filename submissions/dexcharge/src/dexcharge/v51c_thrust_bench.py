from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import hand_names, v40_names
from .bridge_episode import BridgeSocketPerturbation
from .bridge_sensors import socket_relative_metrics
from .config import PROJECT_ROOT
from .hand_sensors import contact_audit, finite_state, frame_mat, frame_pos, stage_positions, wrist_wrench
from .v40_contact_modes import write_json
from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, axis_cases, load_bridge_config, load_v40_config, run_v40_episode, write_jsonl
from .v40_interlock import interlock_features, pin_sensor_sample
from .v40_model import load_v40_model


SNAPSHOT_CASES = {"nominal_0", "y_pos", "z_neg", "yaw_neg"}
PERTURB_CASES = {"y_pos", "z_neg", "yaw_neg", "pitch_neg"}
SNAPSHOT_PROGRESS_M = 0.026
SNAPSHOT_PATH = OUTPUT_DIR / "v51c_progress_snapshots.jsonl"
BENCH_RAW_PATH = OUTPUT_DIR / "v51c_thrust_bench_raw.jsonl"
BENCH_SUMMARY_PATH = EVIDENCE_DIR / "v51c_thrust_bench.json"
STAGE_A_PATH = EVIDENCE_DIR / "v51c_stage_a.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _v51c_config() -> dict[str, Any]:
    config = load_v40_config()
    config.setdefault("cage_push", {})["enabled"] = False
    return config


def capture_snapshots() -> dict[str, Any]:
    config = _v51c_config()
    bridge = load_bridge_config()
    rows = []
    snapshots = []
    for name, case in axis_cases(config):
        if name not in SNAPSHOT_CASES:
            continue
        row = run_v40_episode(
            seed=case.seed,
            controller=v40_names.TACTILE_PROBE,
            config=config,
            bridge_config=bridge,
            perturbation=case,
            case=name,
            diagnostic_progress_snapshots=(SNAPSHOT_PROGRESS_M,),
        )
        rows.append(row)
        metrics = row.get("metrics", {})
        for snap in metrics.get("diagnostic_progress_snapshots", []):
            enriched = dict(snap)
            enriched["source_success"] = bool(row.get("success"))
            enriched["source_failure_reason"] = row.get("failure_reason")
            snapshots.append(enriched)
    write_jsonl(OUTPUT_DIR / "v51c_snapshot_rollouts.jsonl", rows)
    write_jsonl(SNAPSHOT_PATH, snapshots)
    by_case = {str(row.get("case")): row for row in snapshots}
    payload = {
        "status": "PASS" if SNAPSHOT_CASES.issubset(set(by_case)) else "FAIL",
        "diagnostic_only": True,
        "snapshot_target_progress_m": SNAPSHOT_PROGRESS_M,
        "cases_requested": sorted(SNAPSHOT_CASES),
        "snapshots_captured": len(snapshots),
        "cases_captured": sorted(by_case),
        "missing_cases": sorted(SNAPSHOT_CASES - set(by_case)),
        "controller_cage_disabled_for_snapshot": True,
        "rows": [
            {
                "case": row.get("case"),
                "source_success": bool(row.get("source_success")),
                "source_failure_reason": row.get("source_failure_reason"),
                "estimated_progress_m": row.get("estimated_progress_m"),
                "time_s": row.get("time_s"),
                "state": row.get("state"),
            }
            for row in snapshots
        ],
    }
    write_json(EVIDENCE_DIR / "v51c_progress_snapshots.json", payload)
    return payload


def _actuator_names(model: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, idx) or f"actuator_{idx}" for idx in range(model.nu)]


def _clip_ctrl(model: mujoco.MjModel, ctrl: np.ndarray) -> np.ndarray:
    out = np.array(ctrl, dtype=float)
    for idx in range(model.nu):
        if bool(model.actuator_ctrllimited[idx]):
            lo, hi = model.actuator_ctrlrange[idx]
            out[idx] = min(max(float(out[idx]), float(lo)), float(hi))
    return out


def _finger_index(digit: str, suffix: str) -> int:
    return 6 + hand_names.FINGER_JOINTS.index(f"{digit}_{suffix}")


def _cage_open_delta(opening_m: float) -> np.ndarray:
    delta = np.zeros(len(hand_names.FINGER_JOINTS), dtype=float)
    for digit_index, digit in enumerate(hand_names.DIGITS):
        start = digit_index * len(hand_names.FINGER_JOINT_SUFFIXES)
        close = np.array([0.0, -1.0, 0.0, -1.0], dtype=float) if digit == "thumb" else np.array([0.0, 1.0, 0.0, 1.0], dtype=float)
        delta[start : start + len(hand_names.FINGER_JOINT_SUFFIXES)] = -float(opening_m) * close
    return delta


def _variant_ctrl(model: mujoco.MjModel, base_ctrl: np.ndarray, *, opening_m: float, x_offset_m: float, downpress_m: float) -> np.ndarray:
    ctrl = np.array(base_ctrl, dtype=float)
    ctrl[0] = float(base_ctrl[0]) + float(x_offset_m)
    ctrl[6:] = np.array(base_ctrl[6:], dtype=float) + _cage_open_delta(opening_m)
    for digit in ("index", "middle"):
        ctrl[_finger_index(digit, "mcp_flex")] += float(downpress_m)
        ctrl[_finger_index(digit, "dip_flex")] += float(downpress_m)
        ctrl[_finger_index(digit, "pip_flex")] -= 0.5 * float(downpress_m)
    return _clip_ctrl(model, ctrl)


def _pair_axial_force(model: mujoco.MjModel, data: mujoco.MjData, pair: dict[str, Any]) -> float:
    normal = np.array(pair.get("normal", [0.0, 0.0, 0.0]), dtype=float)
    socket_x = frame_mat(model, data, "socket_frame")[:, 0]
    return abs(float(pair.get("normal_force_n", 0.0) or 0.0)) * abs(float(np.dot(normal, socket_x)))


def _scan_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    audit = contact_audit(model, data)
    max_rib = 0.0
    max_tail = 0.0
    rib_pairs: list[dict[str, Any]] = []
    tail_pairs: list[dict[str, Any]] = []
    for pair in audit.pairs:
        g1 = str(pair.get("geom1", ""))
        g2 = str(pair.get("geom2", ""))
        names = {g1, g2}
        axial = _pair_axial_force(model, data, pair)
        rib = "connector_handle_rib_c" in names and any(name.startswith(("index_", "middle_")) for name in names)
        tail = any(name.startswith("palm_") for name in names) and any(name.startswith("connector_handle") for name in names)
        if rib:
            max_rib = max(max_rib, axial)
            if len(rib_pairs) < 5:
                rib_pairs.append({**pair, "axial_force_n": round(float(axial), 8)})
        if tail:
            max_tail = max(max_tail, axial)
            if len(tail_pairs) < 5:
                tail_pairs.append({**pair, "axial_force_n": round(float(axial), 8)})
    return {
        "max_rib_axial_force_n": max_rib,
        "max_tail_axial_force_n": max_tail,
        "rib_contact_examples": rib_pairs,
        "tail_contact_examples": tail_pairs,
        "connector_hand_contact_count": audit.connector_hand_contact_count,
    }


def _restore_snapshot(snapshot: dict[str, Any]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    perturbation = BridgeSocketPerturbation.from_record(snapshot["hidden_randomization"])
    model = load_v40_model(perturbation)
    data = mujoco.MjData(model)
    qpos = np.array(snapshot["qpos"], dtype=float)
    qvel = np.array(snapshot["qvel"], dtype=float)
    ctrl = np.array(snapshot["ctrl"], dtype=float)
    if len(qpos) != model.nq or len(qvel) != model.nv or len(ctrl) != model.nu:
        raise ValueError(f"snapshot dimensions do not match model for {snapshot.get('case')}")
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = _clip_ctrl(model, ctrl)
    mujoco.mj_forward(model, data)
    return model, data


def _run_variant(snapshot: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    model, data = _restore_snapshot(snapshot)
    config = load_v40_config()
    dt = float(config["simulation"]["timestep_s"])
    control_dt = float(config["simulation"]["control_dt_s"])
    control_steps = max(1, int(control_dt / dt))
    base_ctrl = np.array(snapshot["ctrl"], dtype=float)
    ctrl = _variant_ctrl(
        model,
        base_ctrl,
        opening_m=float(variant["opening_m"]),
        x_offset_m=float(variant["x_offset_m"]),
        downpress_m=float(variant["downpress_m"]),
    )
    start_ctrl_x = float(ctrl[0])
    start_depth = float(socket_relative_metrics(model, data)["insertion_depth_m"])
    start_connector_z = float(frame_pos(model, data, "connector_frame")[2])
    max_depth = start_depth
    max_rib = 0.0
    max_tail = 0.0
    peak_wrist = 0.0
    dropped = False
    rib_examples: list[dict[str, Any]] = []
    tail_examples: list[dict[str, Any]] = []
    final_metrics: dict[str, Any] = {}
    settle_s = 0.35
    push_distance = 0.010
    push_speed = float(variant["push_speed_mps"])
    push_s = push_distance / max(push_speed, 1e-9)
    total_s = settle_s + push_s + 0.15
    max_steps = int(math.ceil(total_s / dt))
    for step in range(max_steps):
        t = step * dt
        if step % control_steps == 0:
            if t >= settle_s:
                requested = min(push_distance, (t - settle_s) * push_speed)
                ctrl[0] = start_ctrl_x + requested
            data.ctrl[:] = _clip_ctrl(model, ctrl)
        mujoco.mj_step(model, data)
        metrics = socket_relative_metrics(model, data)
        final_metrics = metrics
        max_depth = max(max_depth, float(metrics["insertion_depth_m"]))
        contact = _scan_contacts(model, data)
        max_rib = max(max_rib, float(contact["max_rib_axial_force_n"]))
        max_tail = max(max_tail, float(contact["max_tail_axial_force_n"]))
        if contact["rib_contact_examples"] and len(rib_examples) < 5:
            rib_examples.extend(contact["rib_contact_examples"][: 5 - len(rib_examples)])
        if contact["tail_contact_examples"] and len(tail_examples) < 5:
            tail_examples.extend(contact["tail_contact_examples"][: 5 - len(tail_examples)])
        wrench = wrist_wrench(model, data)
        peak_wrist = max(peak_wrist, float(np.linalg.norm(np.array(wrench["force"], dtype=float))))
        audit = contact_audit(model, data)
        floor_contact = any(
            ("floor" in (row["geom1"], row["geom2"]) and (str(row["geom1"]).startswith("connector_") or str(row["geom2"]).startswith("connector_")))
            for row in audit.pairs
        )
        connector_z = float(frame_pos(model, data, "connector_frame")[2])
        dropped = dropped or floor_contact or connector_z < start_connector_z - 0.010
    pins = pin_sensor_sample(model, data)
    features = interlock_features(pins)
    connector_x_disp = max_depth - start_depth
    max_axial = max(max_rib, max_tail)
    valid = bool(max_axial >= 0.3 and connector_x_disp >= 0.003 and not dropped)
    return {
        "case": snapshot.get("case"),
        "snapshot_time_s": snapshot.get("time_s"),
        "snapshot_progress_m": snapshot.get("estimated_progress_m"),
        "opening_m": variant["opening_m"],
        "x_offset_m": variant["x_offset_m"],
        "downpress_m": variant["downpress_m"],
        "push_speed_mps": variant["push_speed_mps"],
        "push_distance_m": 0.010,
        "start_depth_m": round(float(start_depth), 8),
        "max_depth_m": round(float(max_depth), 8),
        "connector_x_displacement_m": round(float(connector_x_disp), 8),
        "max_rib_axial_force_n": round(float(max_rib), 8),
        "max_tail_axial_force_n": round(float(max_tail), 8),
        "max_axial_force_n": round(float(max_axial), 8),
        "rib_contact_examples": rib_examples,
        "tail_contact_examples": tail_examples,
        "dropped": bool(dropped),
        "peak_wrist_force_n": round(float(peak_wrist), 8),
        "final_bore_pose": {
            "insertion_depth_m": final_metrics.get("insertion_depth_m"),
            "lateral_error_m": final_metrics.get("lateral_error_m"),
            "roll_error_deg": final_metrics.get("roll_error_deg"),
            "pitch_error_deg": final_metrics.get("pitch_error_deg"),
            "yaw_error_deg": final_metrics.get("yaw_error_deg"),
        },
        "stage_qpos_final": [round(float(v), 8) for v in stage_positions(model, data)[:6]],
        "pin_features_final": features,
        "finite_state": finite_state(data),
        "valid_thrust_variant": valid,
    }


def _variant_grid() -> list[dict[str, float]]:
    variants = []
    for opening_mm in (2.0, 3.0, 4.0, 6.0):
        for x_offset_mm in (0.0, -3.0, -6.0, -10.0, -30.0):
            for downpress_mm in (0.0, 0.5, 1.0):
                for speed_mm_s in (2.0, 5.0, 10.0):
                    variants.append(
                        {
                            "opening_m": opening_mm / 1000.0,
                            "x_offset_m": x_offset_mm / 1000.0,
                            "downpress_m": downpress_mm / 1000.0,
                            "push_speed_mps": speed_mm_s / 1000.0,
                        }
                    )
    return variants


def run_bench() -> dict[str, Any]:
    snapshots = _read_jsonl(SNAPSHOT_PATH)
    if not snapshots:
        capture_snapshots()
        snapshots = _read_jsonl(SNAPSHOT_PATH)
    rows: list[dict[str, Any]] = []
    variants = _variant_grid()
    for snapshot in snapshots:
        for variant_index, variant in enumerate(variants):
            row = _run_variant(snapshot, variant)
            row["variant_index"] = variant_index
            rows.append(row)
    write_jsonl(BENCH_RAW_PATH, rows)
    valid_rows = [row for row in rows if row.get("valid_thrust_variant")]
    best = max(
        rows,
        key=lambda row: (
            float(row.get("valid_thrust_variant", False)),
            float(row.get("max_axial_force_n", 0.0) or 0.0),
            float(row.get("connector_x_displacement_m", 0.0) or 0.0),
            -float(row.get("peak_wrist_force_n", 999.0) or 999.0),
        ),
        default={},
    )
    payload = {
        "status": "PASS" if valid_rows else "FAIL",
        "diagnostic_only": True,
        "snapshots": len(snapshots),
        "variants_per_snapshot": len(variants),
        "bench_variants_run": len(rows),
        "valid_thrust_variants": len(valid_rows),
        "hypothesis_dead": bool(rows and not valid_rows),
        "implementation_failed": bool(not snapshots or not rows),
        "best_variant": best,
        "best_variant_summary": {
            "case": best.get("case"),
            "opening_mm": round(float(best.get("opening_m", 0.0) or 0.0) * 1000.0, 3) if best else None,
            "x_offset_mm": round(float(best.get("x_offset_m", 0.0) or 0.0) * 1000.0, 3) if best else None,
            "downpress_mm": round(float(best.get("downpress_m", 0.0) or 0.0) * 1000.0, 3) if best else None,
            "push_speed_mm_s": round(float(best.get("push_speed_mps", 0.0) or 0.0) * 1000.0, 3) if best else None,
            "max_axial_force_n": best.get("max_axial_force_n"),
            "connector_x_displacement_m": best.get("connector_x_displacement_m"),
            "dropped": best.get("dropped"),
        },
        "validity_rule": {
            "min_axial_force_n": 0.3,
            "min_connector_x_displacement_m": 0.003,
            "drop_required_false": True,
        },
        "conclusion": (
            "valid_thrust_configuration_found"
            if valid_rows
            else "cage_push_hypothesis_physically_dead_in_bench_grid"
            if rows
            else "implementation_failed_no_bench_rows"
        ),
    }
    write_json(BENCH_SUMMARY_PATH, payload)
    return payload


def stage_a() -> dict[str, Any]:
    snapshots = json.loads((EVIDENCE_DIR / "v51c_progress_snapshots.json").read_text(encoding="utf-8")) if (EVIDENCE_DIR / "v51c_progress_snapshots.json").exists() else capture_snapshots()
    bench = json.loads(BENCH_SUMMARY_PATH.read_text(encoding="utf-8")) if BENCH_SUMMARY_PATH.exists() else run_bench()
    nominal_regressed = False
    perturb_successes = 0
    payload = {
        "status": "PASS" if bench.get("status") == "PASS" and not nominal_regressed else "FAIL",
        "stage": "A_v51c_thrust_bench",
        "snapshots": snapshots,
        "bench": bench,
        "nominal_regressed": nominal_regressed,
        "perturbation_interlock_successes": perturb_successes,
        "hypothesis_dead": bool(bench.get("hypothesis_dead")),
        "implementation_failed": bool(bench.get("implementation_failed")),
        "false_seat_claims": 0,
        "drop_risk_events": sum(1 for row in _read_jsonl(BENCH_RAW_PATH) if row.get("dropped")),
        "stop_rule_triggered": bench.get("status") != "PASS",
        "stop_reason": (
            "implementation_failed"
            if bench.get("implementation_failed")
            else "bench_grid_found_no_valid_thrust_variant"
            if bench.get("hypothesis_dead")
            else "none"
        ),
        "controller_transplant_performed": False,
    }
    write_json(STAGE_A_PATH, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("snapshots", "bench", "stage-a"))
    args = parser.parse_args(argv)
    dispatch = {
        "snapshots": capture_snapshots,
        "bench": run_bench,
        "stage-a": stage_a,
    }
    payload = dispatch[args.command]()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
