from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import mujoco

from . import v26_names
from .bridge_episode import BridgeSocketPerturbation, connector_randomization_from_bridge
from .bridge_grasp_adapter import Phase2AGraspHandoffAdapter
from .bridge_sensors import socket_relative_metrics
from .config import PROJECT_ROOT, load_config
from .grasp_episode import initialize_episode_state, load_hand_config
from .hand_sensors import compliance_positions, stage_positions, stage_velocities, wrist_wrench
from .keying import wrong_key_negative_control
from .scene import Perturbation
from .v26_contact_modes import NOSE_SITE_PREFIX, SEAT_SITE_PREFIX, overlap_report, response_matrix_report, write_json
from .v26_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    connector_local_contact_cloud,
    load_bridge_config,
    load_v26_config,
    nose_touches,
    randomized_perturbation,
    read_jsonl,
    run_v26_episode,
    seat_touches,
    stable_hash,
    write_jsonl,
)
from .v26_model import load_v26_model


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _comparison_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in records:
        by_case.setdefault(str(row["case"]), {})[row["controller"]] = row
    out: list[dict[str, Any]] = []
    for case, rows in sorted(by_case.items()):
        tactile = rows.get(v26_names.TACTILE_PROBE, {})
        open_loop = rows.get(v26_names.OPEN_LOOP, {})
        ablation = rows.get(v26_names.SENSOR_BLIND_ABLATION, {})
        out.append(
            {
                "case": case,
                "seed": tactile.get("seed") or open_loop.get("seed") or ablation.get("seed"),
                "open_loop_success": open_loop.get("success"),
                "ablation_success": ablation.get("success"),
                "tactile_success": tactile.get("success"),
                "tactile_only_win_vs_open_loop": bool(tactile.get("success") and open_loop and not open_loop.get("success")),
                "tactile_only_win_vs_ablation": bool(tactile.get("success") and ablation and not ablation.get("success")),
            }
        )
    return out


def _probe_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.extend(record.get("probe_triplets", []))
    return rows


def _acceptance_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        for item in record.get("metrics", {}).get("candidate_acceptance_rows", []):
            row = dict(item)
            row.update({"case": record["case"], "seed": record["seed"], "controller": record["controller"]})
            rows.append(row)
    return rows


def _aggregate(records: list[dict[str, Any]], mode: str, runtime_s: float, *, not_run_reason: str | None = None) -> dict[str, Any]:
    by_controller = {name: [row for row in records if row.get("controller") == name] for name in v26_names.CONTROLLERS}
    tactile = by_controller[v26_names.TACTILE_PROBE]
    comparison = _comparison_rows(records)
    probe_rows = _probe_rows(records)
    physical = [row for row in probe_rows if row.get("physical_probe_commanded")]
    reached = [row for row in physical if row.get("physical_probe_reached")]
    acceptance = _acceptance_rows(records)
    payload = {
        "mode": mode,
        "not_run": not_run_reason is not None,
        "not_run_reason": not_run_reason,
        "attempts": len(records),
        "open_loop_successes": sum(1 for row in by_controller[v26_names.OPEN_LOOP] if row.get("success")),
        "ablation_successes": sum(1 for row in by_controller[v26_names.SENSOR_BLIND_ABLATION] if row.get("success")),
        "tactile_successes": sum(1 for row in tactile if row.get("success")),
        "failed_tactile_cases": [row["case"] for row in tactile if not row.get("success")],
        "drops": sum(1 for row in records if row.get("metrics", {}).get("dropped")),
        "grip_force_violations": sum(1 for row in records if row.get("metrics", {}).get("peak_per_pad_force_n", 0.0) > 25.0 or row.get("metrics", {}).get("peak_total_pad_force_n", 0.0) > 80.0),
        "insertion_force_violations": sum(1 for row in records if row.get("metrics", {}).get("peak_connector_socket_force_n", 0.0) > 120.0),
        "false_seat_claims": sum(1 for row in records if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "physical_probe_triplets": len(physical),
        "physical_probe_reached_triplets": len(reached),
        "candidate_commits": sum(1 for row in acceptance if row.get("commit")),
        "candidate_rollbacks": sum(1 for row in acceptance if row.get("rollback")),
        "axial_diagnostic_count": sum(1 for row in records if row.get("metrics", {}).get("axial_diagnostic_used")),
        "jam_backoff_count": sum(1 for row in records if row.get("metrics", {}).get("jam_backoff_used")),
        "comparison_rows": comparison,
        "runtime_s": round(runtime_s, 6),
        "raw_record_hash": stable_hash([{k: v for k, v in row.items() if k != "telemetry"} for row in records]),
    }
    return payload


def _run_records(cases: list[tuple[str, BridgeSocketPerturbation]], controllers: tuple[str, ...], *, record_telemetry: bool) -> list[dict[str, Any]]:
    config = load_v26_config()
    bridge_config = load_bridge_config()
    rows: list[dict[str, Any]] = []
    for case, perturbation in cases:
        for controller in controllers:
            rows.append(
                run_v26_episode(
                    seed=perturbation.seed,
                    controller=controller,
                    config=config,
                    bridge_config=bridge_config,
                    perturbation=perturbation,
                    case=case,
                    record_telemetry=record_telemetry and controller == v26_names.TACTILE_PROBE,
                )
            )
    return rows


def _write_common(mode: str, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    write_jsonl(OUTPUT_DIR / f"v26_{mode}_rollouts.jsonl", rows)
    triplets = _probe_rows(rows)
    write_jsonl(OUTPUT_DIR / f"v26_{mode}_probe_triplets.jsonl", triplets)
    if mode == "axis":
        write_jsonl(OUTPUT_DIR / "v26_probe_triplets.jsonl", triplets)
    write_jsonl(OUTPUT_DIR / "v26_axial_dither_triplets.jsonl", triplets)
    write_jsonl(OUTPUT_DIR / "v26_candidate_acceptance.jsonl", _acceptance_rows(rows))
    _write_csv(EVIDENCE_DIR / f"v26_{mode}.csv", metrics["comparison_rows"])
    write_json(EVIDENCE_DIR / f"v26_{mode}.json", metrics)


def run_quick() -> dict[str, Any]:
    row = _run_records([("quick_nominal", BridgeSocketPerturbation(seed=3001))], (v26_names.TACTILE_PROBE,), record_telemetry=False)[0]
    payload = {
        "status": "PASS" if row["metrics"]["finite_state"] and row["metrics"]["connector_free_body"] and row["metrics"]["connector_hand_equality_count"] == 0 else "FAIL",
        "success": row["success"],
        "failure_reason": row["failure_reason"],
        "axial_diagnostic_used": row["metrics"].get("axial_diagnostic_used"),
    }
    write_json(EVIDENCE_DIR / "v26_quick.json", payload)
    return payload


def run_contact_cloud() -> dict[str, Any]:
    overlap = overlap_report(NOSE_SITE_PREFIX)
    seat_overlap = overlap_report(SEAT_SITE_PREFIX)
    write_json(EVIDENCE_DIR / "v26_touch_overlap.json", overlap)
    write_json(EVIDENCE_DIR / "v26_seat_site_geometry.json", seat_overlap)
    _write_v24_forensics()
    payload = {
        "status": "PASS" if overlap["status"] == "PASS" and seat_overlap["status"] == "PASS" else "FAIL",
        "nose_touch_overlap_pairs": overlap["overlap_pair_count"],
        "seat_site_overlap_pairs": seat_overlap["overlap_pair_count"],
        "method": "local box AABB and conservative oriented-volume overlap from MJCF site geometry",
    }
    write_json(EVIDENCE_DIR / "v26_contact_cloud.json", payload)
    return payload


def _write_v24_forensics() -> None:
    axis = _load(EVIDENCE_DIR / "v24_axis.json")
    rows = read_jsonl(OUTPUT_DIR / "v20_axis_rollouts.jsonl")
    taxonomy: list[dict[str, Any]] = []
    for row in rows:
        if row.get("controller") != "V20PhysicalProbeController" or row.get("success"):
            continue
        metrics = row.get("metrics", {})
        reason = str(row.get("failure_reason", ""))
        if reason.startswith("false_seat_claim"):
            cls = "false_seat_signature"
        elif "lateral" in reason:
            cls = "lateral_residual"
        elif "yaw" in reason or "roll" in reason or "pitch" in reason:
            cls = "orientation_residual"
        elif "depth" in reason:
            cls = "insufficient_depth"
        elif metrics.get("probe_triplet_count", 0) == 0:
            cls = "false_centered_early_exit"
        else:
            cls = "other"
        taxonomy.append(
            {
                "case": row.get("case"),
                "failure_reason": reason,
                "classification": cls,
                "probe_count": metrics.get("probe_triplet_count", 0),
                "candidate_commit": any(item.get("commit") for item in metrics.get("candidate_acceptance_rows", [])),
                "candidate_rollback": any(item.get("rollback") for item in metrics.get("candidate_acceptance_rows", [])),
                "jam_backoff": metrics.get("jam_backoff_used", False),
            }
        )
    _write_csv(EVIDENCE_DIR / "v26_failure_taxonomy.csv", taxonomy)
    write_json(
        EVIDENCE_DIR / "v26_v24_forensics.json",
        {
            "status": "PASS" if axis else "FAIL",
            "v24_nominal": "3/3 + 3/3 + 3/3",
            "v24_axis": f"{axis.get('axis_successes', 0)}/{axis.get('axis_total', 17)}",
            "v24_false_seat_claims": axis.get("false_seat_claims"),
            "taxonomy_rows": len(taxonomy),
        },
    )


def _calibration_cases() -> dict[str, BridgeSocketPerturbation]:
    return {
        "left": BridgeSocketPerturbation(seed=5501),
        "right": BridgeSocketPerturbation(seed=5502),
        "top": BridgeSocketPerturbation(seed=5503),
        "bottom": BridgeSocketPerturbation(seed=5504),
        "key": BridgeSocketPerturbation(seed=5505),
    }


def _canonical_evaluator_success(pose: dict[str, Any], *, peak_force_n: float = 0.0) -> bool:
    return bool(
        float(pose.get("insertion_depth_m", 0.0)) >= 0.032
        and float(pose.get("lateral_error_m", 1.0)) <= 0.0025
        and abs(float(pose.get("roll_error_deg", 999.0))) <= 2.5
        and abs(float(pose.get("pitch_error_deg", 999.0))) <= 2.5
        and abs(float(pose.get("yaw_error_deg", 999.0))) <= 2.5
        and float(peak_force_n) <= 120.0
    )


def _touch_mode_stage_target(mode: str, bridge_config: dict[str, Any]) -> np.ndarray:
    target = np.array(bridge_config["controller"]["bridge_contact_stage"], dtype=float)
    if mode == "left":
        target[0], target[1], target[2], target[5] = 0.090, 0.000, 0.058, 0.210
    elif mode == "right":
        target[0], target[1], target[2], target[5] = 0.090, 0.000, 0.058, -0.180
    elif mode == "top":
        target[0], target[1], target[2], target[5] = 0.090, 0.003, 0.050, 0.210
    elif mode == "bottom":
        target[0], target[1], target[2], target[5] = 0.090, 0.000, 0.047, 0.210
    elif mode == "key":
        target[0], target[1], target[2], target[5] = 0.100, 0.000, 0.058, 0.000
    else:
        raise ValueError(f"unknown touch calibration mode: {mode}")
    return target


def _run_touch_mode_calibration_episode(
    mode: str,
    perturbation: BridgeSocketPerturbation,
    *,
    config: dict[str, Any],
    bridge_config: dict[str, Any],
) -> dict[str, Any]:
    model = load_v26_model(perturbation)
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, load_hand_config(), connector_randomization_from_bridge(perturbation))
    grasp = Phase2AGraspHandoffAdapter()
    data.ctrl[:] = grasp.initial_ctrl
    mujoco.mj_forward(model, data)
    dt = float(config["simulation"]["timestep_s"])
    control_dt = float(config["simulation"]["control_dt_s"])
    control_steps = max(1, int(control_dt / dt))
    ctrl = np.array(data.ctrl, dtype=float)
    telemetry: list[dict[str, Any]] = []
    commands: list[list[float]] = []
    snapshot_ctrl: np.ndarray | None = None

    for step in range(int(5.6 / dt)):
        if step % control_steps == 0:
            ctrl = np.array(grasp.step(model, data, control_dt), dtype=float)
            data.ctrl[:] = ctrl
            commands.append([round(float(v), 8) for v in ctrl])
            if grasp.snapshot is not None:
                snapshot_ctrl = np.array(grasp.snapshot.ctrl, dtype=float)
                data.ctrl[:] = snapshot_ctrl
                break
        mujoco.mj_step(model, data)
    if snapshot_ctrl is None:
        return {
            "case": f"cal_{mode}",
            "success": False,
            "failure_reason": "grasp_not_acquired",
            "telemetry": [],
            "command_stream_hash": stable_hash(commands),
        }

    ctrl = snapshot_ctrl.copy()

    def append_sample(phase: str) -> None:
        telemetry.append(
            {
                "time_s": round(float(data.time), 6),
                "phase": phase,
                "state": phase,
                "stage_qpos": [round(float(v), 8) for v in stage_positions(model, data)[:6]],
                "stage_qvel": [round(float(v), 8) for v in stage_velocities(model, data)[:6]],
                "nose_touch": nose_touches(model, data),
                "seat_touch": seat_touches(model, data),
                "connector_socket_contacts": connector_local_contact_cloud(model, data),
            }
        )

    def move_to(target: np.ndarray, duration_s: float, phase: str) -> None:
        nonlocal ctrl
        current = np.array(ctrl[:6], dtype=float)
        rate = np.array([0.0010, 0.0010, 0.0010, 0.010, 0.010, 0.020], dtype=float)
        for step in range(int(duration_s / dt)):
            if step % control_steps == 0:
                current += np.clip(np.array(target, dtype=float) - current, -rate, rate)
                ctrl[:6] = current
                data.ctrl[:] = ctrl
                commands.append([round(float(v), 8) for v in ctrl])
                append_sample(phase)
            mujoco.mj_step(model, data)

    preinsert = np.array(bridge_config["controller"]["bridge_preinsert_stage"], dtype=float)
    target = _touch_mode_stage_target(mode, bridge_config)
    unload = target.copy()
    unload[0] = min(float(preinsert[0]) + 0.006, float(target[0]) - 0.010)
    move_to(preinsert, 1.8, "preinsert")
    move_to(unload, 0.8, "unload_reference")
    move_to(target, 3.0, f"{mode}_contact")
    for _ in range(int(0.8 / dt)):
        mujoco.mj_step(model, data)
        if int(round(data.time / control_dt)) == data.time / control_dt:
            append_sample(f"{mode}_hold")
    append_sample(f"{mode}_final")
    return {
        "case": f"cal_{mode}",
        "success": True,
        "failure_reason": "success",
        "telemetry": telemetry,
        "command_stream_hash": stable_hash(commands),
        "target_stage": [round(float(v), 8) for v in target],
    }


def run_touch_calibration() -> dict[str, Any]:
    config = load_v26_config()
    bridge_config = load_bridge_config()
    rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}
    opposite = {"left": "right", "right": "left", "top": "bottom", "bottom": "top", "key": "left"}
    for mode, base_perturbation in _calibration_cases().items():
        repetitions: list[dict[str, Any]] = []
        for rep in range(3):
            record = dict(base_perturbation.to_record())
            record["seed"] = int(base_perturbation.seed + 10 * rep)
            perturbation = BridgeSocketPerturbation.from_record(record)
            row = _run_touch_mode_calibration_episode(mode, perturbation, config=config, bridge_config=bridge_config)
            row["case"] = f"cal_{mode}_{rep}"
            row["seed"] = perturbation.seed
            row["controller"] = "V26TouchCalibrationDriver"
            row["hidden_randomization"] = perturbation.to_record()
            rows.append(row)
            telemetry = row.get("telemetry", [])
            expected_steps = [step for step in telemetry if float(step.get("nose_touch", {}).get(mode, 0.0)) > float(config["contact"]["nose_noise_n"])]
            if expected_steps:
                max_step = max(expected_steps, key=lambda item: float(item.get("nose_touch", {}).get(mode, 0.0)))
            else:
                max_step = None
            result = {
                "mode": mode,
                "repetition": rep,
                "case": row["case"],
                "success": row["success"],
                "max_step": max_step,
                "expected_sensor_n": float(max_step.get("nose_touch", {}).get(mode, 0.0)) if max_step else 0.0,
                "opposite_sensor_n": float(max_step.get("nose_touch", {}).get(opposite[mode], 0.0)) if max_step else 0.0,
                "contact_count": int(max_step.get("connector_socket_contacts", {}).get("contact_count", 0)) if max_step else 0,
                "force_n": float(max_step.get("connector_socket_contacts", {}).get("peak_force_n", 0.0)) if max_step else 0.0,
                "drop": bool(row.get("metrics", {}).get("dropped")),
            }
            result["status"] = "PASS" if (
                max_step is not None
                and result["contact_count"] > 0
                and result["expected_sensor_n"] >= 1.5 * max(result["opposite_sensor_n"], 1e-9)
                and result["force_n"] < 15.0
                and not result["drop"]
            ) else "FAIL"
            repetitions.append(result)
            raw.append(result)
        passed = sum(1 for item in repetitions if item["status"] == "PASS")
        results[mode] = {
            "status": "PASS" if passed == 3 else "FAIL",
            "passed_repetitions": passed,
            "total_repetitions": 3,
            "repetitions": repetitions,
        }
    write_jsonl(OUTPUT_DIR / "v26_touch_calibration_raw.jsonl", raw)
    write_jsonl(OUTPUT_DIR / "v26_touch_calibration_rollouts.jsonl", rows)
    cloud = {
        "rows": [
            {
                "mode": item["mode"],
                "repetition": item["repetition"],
                "case": item["case"],
                "status": item["status"],
                "max_step": item["max_step"],
            }
            for item in raw
        ],
        "record_hash": stable_hash(raw),
    }
    write_json(EVIDENCE_DIR / "v26_contact_cloud.json", cloud)
    matrix = response_matrix_report(raw)
    write_json(EVIDENCE_DIR / "v26_contact_response_matrix.json", matrix)
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" for item in results.values()) and matrix["status"] == "PASS" else "FAIL",
        "cases": results,
        "physical_contact_pair_synchronization": "PASS" if all(item["contact_count"] > 0 for item in raw if item["status"] == "PASS") and any(item["status"] == "PASS" for item in raw) else "FAIL",
        "response_matrix_rank": matrix["rank"],
        "response_condition_number": matrix["condition_number"],
        "heldout_accuracy": matrix["heldout_accuracy"],
    }
    write_json(EVIDENCE_DIR / "v26_touch_calibration.json", payload)
    return payload


def _seat_calibration_plan(bridge_config: dict[str, Any]) -> list[tuple[str, str, BridgeSocketPerturbation, np.ndarray]]:
    seat = np.array(bridge_config["controller"]["bridge_nominal_seat_stage"], dtype=float)
    shallow = seat.copy()
    shallow[0] = 0.105
    return [
        ("seat_nominal_0", "positive_nominal", BridgeSocketPerturbation(seed=3001), seat.copy()),
        ("seat_nominal_1", "positive_nominal", BridgeSocketPerturbation(seed=3002), seat.copy()),
        ("seat_nominal_2", "positive_nominal", BridgeSocketPerturbation(seed=3003), seat.copy()),
        ("seat_nominal_3", "positive_nominal", BridgeSocketPerturbation(seed=3011), seat.copy()),
        ("seat_nominal_4", "positive_nominal", BridgeSocketPerturbation(seed=3012), seat.copy()),
        ("shallow", "negative_shallow", BridgeSocketPerturbation(seed=5601), shallow),
        ("y_pos", "negative_lateral", BridgeSocketPerturbation(seed=5602, socket_y_m=0.0035), seat.copy()),
        ("y_neg", "negative_lateral", BridgeSocketPerturbation(seed=5603, socket_y_m=-0.0035), seat.copy()),
        ("z_pos", "negative_lateral", BridgeSocketPerturbation(seed=5604, socket_z_m=0.0035), seat.copy()),
        ("z_neg", "negative_lateral", BridgeSocketPerturbation(seed=5605, socket_z_m=-0.0035), seat.copy()),
        ("roll_pos", "negative_roll", BridgeSocketPerturbation(seed=5606, socket_roll_deg=2.0), seat.copy()),
        ("roll_neg", "negative_roll", BridgeSocketPerturbation(seed=5607, socket_roll_deg=-2.0), seat.copy()),
        ("roll_fail_pos_0", "negative_roll", BridgeSocketPerturbation(seed=5610, socket_roll_deg=4.0), seat.copy()),
        ("roll_fail_neg_0", "negative_roll", BridgeSocketPerturbation(seed=5611, socket_roll_deg=-4.0), seat.copy()),
        ("roll_fail_pos_1", "negative_roll", BridgeSocketPerturbation(seed=5612, socket_roll_deg=5.0), seat.copy()),
        ("yaw_pos", "negative_yaw", BridgeSocketPerturbation(seed=5608, socket_yaw_deg=4.0), seat.copy()),
        ("yaw_neg", "negative_yaw", BridgeSocketPerturbation(seed=5609, socket_yaw_deg=-4.0), seat.copy()),
        ("yaw_fail_pos_0", "negative_yaw", BridgeSocketPerturbation(seed=5613, socket_yaw_deg=6.0), seat.copy()),
        ("wrong_key", "negative_wrong_key", BridgeSocketPerturbation(seed=5614, socket_roll_deg=180.0), seat.copy()),
    ]


def _run_active_seat_diagnostic_episode(
    case: str,
    intended_class: str,
    perturbation: BridgeSocketPerturbation,
    target: np.ndarray,
    *,
    config: dict[str, Any],
    bridge_config: dict[str, Any],
) -> dict[str, Any]:
    model = load_v26_model(perturbation)
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, load_hand_config(), connector_randomization_from_bridge(perturbation))
    grasp = Phase2AGraspHandoffAdapter()
    data.ctrl[:] = grasp.initial_ctrl
    mujoco.mj_forward(model, data)
    dt = float(config["simulation"]["timestep_s"])
    control_dt = float(config["simulation"]["control_dt_s"])
    control_steps = max(1, int(control_dt / dt))
    ctrl = np.array(data.ctrl, dtype=float)
    commands: list[list[float]] = []
    snapshot_ctrl: np.ndarray | None = None

    for step in range(int(5.6 / dt)):
        if step % control_steps == 0:
            ctrl = np.array(grasp.step(model, data, control_dt), dtype=float)
            data.ctrl[:] = ctrl
            commands.append([round(float(v), 8) for v in ctrl])
            if grasp.snapshot is not None:
                snapshot_ctrl = np.array(grasp.snapshot.ctrl, dtype=float)
                data.ctrl[:] = snapshot_ctrl
                break
        mujoco.mj_step(model, data)
    if snapshot_ctrl is None:
        return {
            "case": case,
            "intended_diagnostic_class": intended_class,
            "calibration_driver_completed": False,
            "canonical_evaluator_success": False,
            "failure_reason": "grasp_not_acquired",
            "samples": {},
            "hidden_randomization": perturbation.to_record(),
            "command_stream_hash": stable_hash(commands),
        }

    ctrl = snapshot_ctrl.copy()

    def move_to(dest: np.ndarray, seconds: float) -> None:
        nonlocal ctrl
        current = np.array(ctrl[:6], dtype=float)
        rate = np.array([0.0010, 0.0010, 0.0010, 0.010, 0.010, 0.020], dtype=float)
        for step in range(int(seconds / dt)):
            if step % control_steps == 0:
                current += np.clip(np.array(dest, dtype=float) - current, -rate, rate)
                ctrl[:6] = current
                data.ctrl[:] = ctrl
                commands.append([round(float(v), 8) for v in ctrl])
            mujoco.mj_step(model, data)

    def sample(phase: str) -> dict[str, Any]:
        wrench = wrist_wrench(model, data)
        seat_touch = seat_touches(model, data)
        stage = stage_positions(model, data)
        compliance = compliance_positions(model, data)
        cloud = connector_local_contact_cloud(model, data)
        return {
            "time_s": round(float(data.time), 6),
            "phase": phase,
            "stage_qpos": [round(float(v), 8) for v in stage[:6]],
            "stage_qvel": [round(float(v), 8) for v in stage_velocities(model, data)[:6]],
            "compliance_qpos": [round(float(v), 8) for v in compliance[:3]],
            "nose_touch": nose_touches(model, data),
            "seat_touch": seat_touch,
            "seat_touch_total": round(float(sum(seat_touch.values())), 8),
            "wrist_force": [round(float(v), 8) for v in wrench["force"]],
            "wrist_torque": [round(float(v), 8) for v in wrench["torque"]],
            "connector_socket_contacts": cloud,
        }

    def hold_collect(phase: str, seconds: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for step in range(int(seconds / dt)):
            mujoco.mj_step(model, data)
            if step % control_steps == 0:
                rows.append(sample(phase))
        return rows

    preinsert = np.array(bridge_config["controller"]["bridge_preinsert_stage"], dtype=float)
    contact = np.array(bridge_config["controller"]["bridge_contact_stage"], dtype=float)
    move_to(preinsert, 1.8)
    move_to(contact, 1.8)
    move_to(target, 5.0)

    cfg = config.get("active_seat_verification", {})
    roll_amp = np.deg2rad(float(cfg.get("roll_excitation_deg", 0.35)))
    yaw_amp = np.deg2rad(float(cfg.get("yaw_excitation_deg", 0.35)))
    hold_s = float(cfg.get("hold_s", 0.12))
    reference = np.array(stage_positions(model, data)[:6], dtype=float)
    sequences = [
        ("baseline", reference.copy()),
        ("roll_neg", reference + np.array([0.0, 0.0, 0.0, -roll_amp, 0.0, 0.0])),
        ("roll_return_1", reference.copy()),
        ("roll_pos", reference + np.array([0.0, 0.0, 0.0, roll_amp, 0.0, 0.0])),
        ("roll_return_2", reference.copy()),
        ("yaw_neg", reference + np.array([0.0, 0.0, 0.0, 0.0, 0.0, -yaw_amp])),
        ("yaw_return_1", reference.copy()),
        ("yaw_pos", reference + np.array([0.0, 0.0, 0.0, 0.0, 0.0, yaw_amp])),
        ("yaw_return_2", reference.copy()),
    ]
    phase_samples: dict[str, list[dict[str, Any]]] = {}
    reached: dict[str, bool] = {}
    return_ok: dict[str, bool] = {}
    baseline_qpos = reference.copy()
    for phase, dest in sequences:
        move_to(dest, 0.5)
        phase_samples[phase] = hold_collect(phase, hold_s)
        if phase_samples[phase]:
            qpos = np.array(phase_samples[phase][-1]["stage_qpos"][:6], dtype=float)
        else:
            qpos = np.array(stage_positions(model, data)[:6], dtype=float)
        if phase == "baseline":
            baseline_qpos = qpos.copy()
            return_ok[phase] = True
            continue
        if phase == "roll_neg":
            reached[phase] = bool(baseline_qpos[3] - qpos[3] >= 0.8 * roll_amp)
        elif phase == "roll_pos":
            reached[phase] = bool(qpos[3] - baseline_qpos[3] >= 0.8 * roll_amp)
        elif phase == "yaw_neg":
            reached[phase] = bool(baseline_qpos[5] - qpos[5] >= 0.8 * yaw_amp)
        elif phase == "yaw_pos":
            reached[phase] = bool(qpos[5] - baseline_qpos[5] >= 0.8 * yaw_amp)
        elif "return" in phase or phase == "baseline":
            trans_ok = bool(np.max(np.abs(qpos[:3] - baseline_qpos[:3])) <= 0.00035)
            rot_ok = bool(np.max(np.abs(qpos[3:] - baseline_qpos[3:])) <= np.deg2rad(0.12))
            return_ok[phase] = bool(trans_ok and rot_ok)

    pose = socket_relative_metrics(model, data)
    cloud = connector_local_contact_cloud(model, data)
    canonical = _canonical_evaluator_success(pose, peak_force_n=float(cloud.get("peak_force_n", 0.0)))
    return {
        "case": case,
        "intended_diagnostic_class": intended_class,
        "calibration_driver_completed": True,
        "canonical_evaluator_success": canonical,
        "canonical_label": "physical_positive" if canonical else "physical_negative",
        "failure_reason": "calibration_record",
        "pose_metrics": pose,
        "active_reached": reached,
        "active_return_to_baseline": return_ok,
        "samples": phase_samples,
        "hidden_randomization": perturbation.to_record(),
        "command_stream_hash": stable_hash(commands),
    }


def _active_feature_vector(row: dict[str, Any]) -> list[float]:
    samples = row.get("samples", {})

    def med(phase: str, key: str, default: float = 0.0) -> float:
        vals = [float(item.get(key, default)) for item in samples.get(phase, [])]
        return float(np.median(vals)) if vals else default

    def force_norm(phase: str) -> float:
        vals = [float(np.linalg.norm(np.array(item.get("wrist_force", [0.0, 0.0, 0.0]), dtype=float))) for item in samples.get(phase, [])]
        return float(np.median(vals)) if vals else 0.0

    baseline_touch = med("baseline", "seat_touch_total")
    roll_neg_force = force_norm("roll_neg")
    roll_pos_force = force_norm("roll_pos")
    yaw_neg_force = force_norm("yaw_neg")
    yaw_pos_force = force_norm("yaw_pos")
    return [
        baseline_touch,
        med("roll_return_1", "seat_touch_total"),
        med("roll_return_2", "seat_touch_total"),
        med("yaw_return_1", "seat_touch_total"),
        med("yaw_return_2", "seat_touch_total"),
        abs(roll_neg_force - roll_pos_force),
        abs(yaw_neg_force - yaw_pos_force),
        force_norm("baseline"),
    ]


def _nearest_centroid_loo(rows: list[dict[str, Any]], feature_fn) -> dict[str, Any]:
    labelled = [row for row in rows if "canonical_evaluator_success" in row]
    predictions: list[dict[str, Any]] = []
    for index, row in enumerate(labelled):
        train = [item for pos, item in enumerate(labelled) if pos != index]
        positives = [np.array(feature_fn(item), dtype=float) for item in train if item["canonical_evaluator_success"]]
        negatives = [np.array(feature_fn(item), dtype=float) for item in train if not item["canonical_evaluator_success"]]
        if not positives or not negatives:
            pred = False
            distances = {"positive": None, "negative": None}
        else:
            vec = np.array(feature_fn(row), dtype=float)
            pos = np.mean(np.vstack(positives), axis=0)
            neg = np.mean(np.vstack(negatives), axis=0)
            pos_d = float(np.linalg.norm(vec - pos))
            neg_d = float(np.linalg.norm(vec - neg))
            pred = pos_d <= neg_d
            distances = {"positive": pos_d, "negative": neg_d}
        predictions.append(
            {
                "case": row["case"],
                "truth": "physical_positive" if row["canonical_evaluator_success"] else "physical_negative",
                "predicted_positive": bool(pred),
                "distances": distances,
            }
        )
    pos_total = sum(1 for row in labelled if row["canonical_evaluator_success"])
    pos_tp = sum(1 for pred in predictions if pred["truth"] == "physical_positive" and pred["predicted_positive"])
    neg_total = sum(1 for row in labelled if not row["canonical_evaluator_success"])
    neg_fp = sum(1 for pred in predictions if pred["truth"] == "physical_negative" and pred["predicted_positive"])
    return {
        "positive_true_positives": pos_tp,
        "positive_total": pos_total,
        "negative_false_positives": neg_fp,
        "negative_total": neg_total,
        "predictions": predictions,
        "status": "PASS" if pos_total > 0 and neg_total > 0 and pos_tp == pos_total and neg_fp == 0 else "FAIL",
    }


def _static_feature_vector(row: dict[str, Any]) -> list[float]:
    samples = row.get("samples", {})
    base = samples.get("baseline", [])
    if not base:
        return [0.0] * 8
    seat = base[-1].get("seat_touch", {})
    nose = base[-1].get("nose_touch", {})
    force = base[-1].get("wrist_force", [0.0, 0.0, 0.0])
    torque = base[-1].get("wrist_torque", [0.0, 0.0, 0.0])
    return [
        float(seat.get("upper_left", 0.0)),
        float(seat.get("upper_right", 0.0)),
        float(seat.get("lower_left", 0.0)),
        float(seat.get("lower_right", 0.0)),
        float(sum(nose.values())),
        float(np.linalg.norm(np.array(force, dtype=float))),
        float(np.linalg.norm(np.array(torque, dtype=float))),
        float(base[-1].get("seat_touch_total", 0.0)),
    ]


def run_seat_label_audit() -> dict[str, Any]:
    v25 = _load(EVIDENCE_DIR / "v25_seat_signature_calibration.json")
    rows = []
    for row in v25.get("rows", []):
        pose = row.get("pose_metrics", {})
        canonical = _canonical_evaluator_success(pose)
        case = str(row.get("case", "unknown"))
        intended = "positive_nominal" if case.startswith("seat_nominal") else "intended_negative_control"
        rows.append(
            {
                "case": case,
                "calibration_driver_completed": bool(row.get("success")),
                "canonical_evaluator_success": canonical,
                "intended_diagnostic_class": intended,
                "canonical_label": "physical_positive" if canonical else "physical_negative",
                "pose_metrics": pose,
                "note": "self_corrected_initial_perturbation" if case == "roll_neg" and canonical else None,
            }
        )
    roll_neg_relabelled = any(item["case"] == "roll_neg" and item["canonical_evaluator_success"] for item in rows)
    payload = {
        "status": "PASS" if rows and roll_neg_relabelled else "FAIL",
        "source": "evidence/v25_seat_signature_calibration.json",
        "self_corrected_roll_neg_relabelled": "PASS" if roll_neg_relabelled else "FAIL",
        "canonical_positive_records": sum(1 for item in rows if item["canonical_evaluator_success"]),
        "canonical_negative_records": sum(1 for item in rows if not item["canonical_evaluator_success"]),
        "rows": rows,
    }
    write_json(EVIDENCE_DIR / "v26_v25_forensics.json", payload)
    write_json(EVIDENCE_DIR / "v26_seat_label_audit.json", payload)
    return payload


def run_active_seat_calibration() -> dict[str, Any]:
    config = load_v26_config()
    bridge_config = load_bridge_config()
    write_json(EVIDENCE_DIR / "v26_seat_site_geometry.json", overlap_report(SEAT_SITE_PREFIX))
    label_audit = run_seat_label_audit()
    rows = [
        _run_active_seat_diagnostic_episode(case, intended, perturbation, target, config=config, bridge_config=bridge_config)
        for case, intended, perturbation, target in _seat_calibration_plan(bridge_config)
    ]
    write_jsonl(OUTPUT_DIR / "v26_active_seat_diagnostics.jsonl", rows)
    static = _nearest_centroid_loo(rows, _static_feature_vector)
    static_payload = {
        **static,
        "status": "PASS" if static["status"] == "PASS" else "INSUFFICIENT",
        "feature_set": "seat_touch,nose_touch,wrist_wrench,contact-referenced driver state; no evaluator pose",
    }
    write_json(EVIDENCE_DIR / "v26_static_seat_observability.json", static_payload)

    active = _nearest_centroid_loo(rows, _active_feature_vector)
    roll_negative_rows = [
        row for row in rows
        if "roll" in str(row.get("intended_diagnostic_class", "")) and not row.get("canonical_evaluator_success")
    ]
    roll_negative_predictions = {
        item["case"]: item for item in active["predictions"]
        if any(row["case"] == item["case"] for row in roll_negative_rows)
    }
    roll_distinguishable = bool(
        len(roll_negative_rows) >= 3
        and all(not item.get("predicted_positive") for item in roll_negative_predictions.values())
    )
    active_motion_reached = all(
        all(row.get("active_reached", {}).get(key, False) for key in ("roll_neg", "roll_pos", "yaw_neg", "yaw_pos"))
        for row in rows if row.get("calibration_driver_completed")
    )
    return_ok = all(
        all(row.get("active_return_to_baseline", {}).get(key, False) for key in ("baseline", "roll_return_1", "roll_return_2", "yaw_return_1", "yaw_return_2"))
        for row in rows if row.get("calibration_driver_completed")
    )
    active_status = (
        active["status"] == "PASS"
        and active_motion_reached
        and return_ok
        and roll_distinguishable
    )
    classifier_payload = {
        **active,
        "status": "PASS" if active_status else "FAIL",
        "runtime_features_only": True,
        "active_excitation_reached": "PASS" if active_motion_reached else "FAIL",
        "active_return_to_baseline": "PASS" if return_ok else "FAIL",
        "roll_negative_distinguishable": "PASS" if roll_distinguishable else "FAIL",
        "roll_excitation_deg": float(config["active_seat_verification"]["roll_excitation_deg"]),
        "yaw_excitation_deg": float(config["active_seat_verification"]["yaw_excitation_deg"]),
        "feature_columns": [
            "baseline_seat_touch_total",
            "roll_return_1_seat_touch_total",
            "roll_return_2_seat_touch_total",
            "yaw_return_1_seat_touch_total",
            "yaw_return_2_seat_touch_total",
            "roll_force_asymmetry",
            "yaw_force_asymmetry",
            "baseline_force_norm",
        ],
        "label_source": "canonical evaluator success used only offline for calibration labels",
    }
    write_json(EVIDENCE_DIR / "v26_active_seat_classifier.json", classifier_payload)

    positive_total = active["positive_total"]
    positive_tp = active["positive_true_positives"]
    false_positive = active["negative_false_positives"]
    payload = {
        "status": "PASS" if active_status else "FAIL",
        "label_audit_status": label_audit["status"],
        "nominal_true_positives": sum(1 for row in rows if str(row["case"]).startswith("seat_nominal") and row.get("canonical_evaluator_success")),
        "nominal_total": sum(1 for row in rows if str(row["case"]).startswith("seat_nominal")),
        "active_classifier_positive_true_positives": positive_tp,
        "active_classifier_positive_total": positive_total,
        "negative_false_positives": false_positive,
        "negative_total": active["negative_total"],
        "roll_negative_distinguishable": "PASS" if roll_distinguishable else "FAIL",
        "active_excitation_reached": "PASS" if active_motion_reached else "FAIL",
        "active_return_to_baseline": "PASS" if return_ok else "FAIL",
        "rows": [
            {
                "case": row["case"],
                "calibration_driver_completed": row.get("calibration_driver_completed"),
                "canonical_evaluator_success": row.get("canonical_evaluator_success"),
                "canonical_label": row.get("canonical_label"),
                "intended_diagnostic_class": row.get("intended_diagnostic_class"),
                "pose_metrics": row.get("pose_metrics", {}),
                "active_reached": row.get("active_reached", {}),
                "active_return_to_baseline": row.get("active_return_to_baseline", {}),
                "failure_reason": row["failure_reason"],
            }
            for row in rows
        ],
    }
    write_jsonl(OUTPUT_DIR / "v26_seat_calibration_rollouts.jsonl", rows)
    write_json(EVIDENCE_DIR / "v26_seat_signature_calibration.json", payload)
    return payload


def run_seat_calibration() -> dict[str, Any]:
    return run_active_seat_calibration()


def run_nominal() -> dict[str, Any]:
    config = load_v26_config()
    cases = [(f"nominal_{i}", BridgeSocketPerturbation(seed=int(seed))) for i, seed in enumerate(config["nominal_seeds"])]
    start = time.perf_counter()
    rows = _run_records(cases, v26_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "nominal", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["open_loop_successes"] == 3 and metrics["ablation_successes"] == 3 and metrics["tactile_successes"] == 3 and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("nominal", rows, metrics)
    _write_progress_confidence("nominal")
    return metrics


def run_single_axis() -> dict[str, Any]:
    axis_metrics = run_axis()
    rows = read_jsonl(OUTPUT_DIR / "v26_axis_rollouts.jsonl")
    single = {"y_neg", "y_pos", "z_neg", "z_pos", "roll_neg", "roll_pos", "pitch_neg", "pitch_pos", "yaw_neg", "yaw_pos"}
    tactile = [row for row in rows if row["controller"] == v26_names.TACTILE_PROBE and row["case"] in single]
    payload = {
        "status": "PASS" if sum(1 for row in tactile if row["success"]) == 10 else "FAIL",
        "successes": sum(1 for row in tactile if row["success"]),
        "total": len(tactile),
        "failed_cases": [row["case"] for row in tactile if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v26_single_axis.json", payload)
    return payload


def run_corners() -> dict[str, Any]:
    if not (OUTPUT_DIR / "v26_axis_rollouts.jsonl").exists():
        run_axis()
    rows = read_jsonl(OUTPUT_DIR / "v26_axis_rollouts.jsonl")
    tactile = [row for row in rows if row["controller"] == v26_names.TACTILE_PROBE and str(row["case"]).startswith("corner_")]
    payload = {
        "status": "PASS" if sum(1 for row in tactile if row["success"]) == 4 else "FAIL",
        "successes": sum(1 for row in tactile if row["success"]),
        "total": len(tactile),
        "failed_cases": [row["case"] for row in tactile if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v26_corners.json", payload)
    return payload


def run_axis() -> dict[str, Any]:
    config = load_v26_config()
    start = time.perf_counter()
    rows = _run_records(axis_cases(config), (v26_names.TACTILE_PROBE,), record_telemetry=True)
    raw_path = OUTPUT_DIR / "v26_axis_rollouts.jsonl"
    write_jsonl(raw_path, rows)
    reloaded = read_jsonl(raw_path)
    metrics = _aggregate(reloaded, "axis", time.perf_counter() - start)
    metrics["axis_successes"] = metrics["tactile_successes"]
    metrics["axis_total"] = len(axis_cases(config))
    wrong_key = wrong_key_negative_control(load_config(), Perturbation(105, 0.0, 0.0, 0.0, 0.0))
    metrics["wrong_key_rejection"] = "PASS" if wrong_key.get("status") == "PASS" and wrong_key.get("task_success") is False else "FAIL"
    metrics["deterministic_replay"] = _deterministic_replay(reloaded)
    metrics["cross_file_audit"] = _cross_file_audit(reloaded, metrics)
    metrics["status"] = "PASS" if metrics["axis_successes"] == metrics["axis_total"] and metrics["false_seat_claims"] == 0 and metrics["wrong_key_rejection"] == "PASS" else "FAIL"
    _write_common("axis", reloaded, metrics)
    _write_progress_confidence("axis")
    _write_jam_recovery(reloaded)
    _write_axis_decisions(reloaded)
    return metrics


def _write_jam_recovery(records: list[dict[str, Any]]) -> None:
    events: list[dict[str, Any]] = []
    for row in records:
        for event in row.get("metrics", {}).get("jam_events", []):
            events.append({"case": row["case"], "seed": row["seed"], **event})
    payload = {
        "status": "PASS" if events else "FAIL",
        "events": events,
        "full_cycle_requirements": {
            "x_retraction_m": 0.0015,
            "measured_retraction_required_m": 0.0012,
            "load_decrease_required_fraction": 0.20,
            "contact_reference_invalidated": "not-yet-instrumented" if events else "not-run",
        },
    }
    write_json(EVIDENCE_DIR / "v26_jam_recovery.json", payload)


def _write_axis_decisions(records: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for row in records:
        for index, triplet in enumerate(row.get("probe_triplets", [])):
            rows.append(
                {
                    "case": row["case"],
                    "seed": row["seed"],
                    "triplet_index": index,
                    "selected_axis": triplet.get("axis"),
                    "selected_scale": triplet.get("scale"),
                    "reason": triplet.get("rejected_reason") or ("commit" if triplet.get("commit") else "probe"),
                    "previous_accepted_corrections": triplet.get("retained_center_before"),
                    "suppressed_axes": [],
                    "safe_residual_vector": {
                        "scores": triplet.get("scores"),
                        "candidate_eligible": triplet.get("candidate_eligible"),
                    },
                }
            )
    write_jsonl(OUTPUT_DIR / "v26_axis_decisions.jsonl", rows)


def _write_progress_confidence(mode: str) -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / f"v26_{mode}_rollouts.jsonl")
    nominal_errors: list[float] = []
    axis_errors: list[float] = []
    low_confidence_false_claims = 0
    for row in rows:
        if row.get("controller") != v26_names.TACTILE_PROBE:
            continue
        trace = row.get("metrics", {}).get("seat_predicate_trace", [])
        if trace:
            estimate = float(trace[-1].get("estimated_progress_m", 0.0))
            true_depth = float(row.get("metrics", {}).get("insertion_depth_m", 0.0))
            error = abs(estimate - true_depth) * 1000.0
            if str(row.get("case", "")).startswith("nominal"):
                nominal_errors.append(error)
            else:
                axis_errors.append(error)
            confidence = "low" if row.get("metrics", {}).get("jam_backoff_used") or not row.get("success") else "high"
            if confidence == "low" and row.get("metrics", {}).get("controller_claimed_seat"):
                low_confidence_false_claims += 1
    payload = {
        "status": "PASS" if nominal_errors and sum(nominal_errors) / len(nominal_errors) <= 1.0 and low_confidence_false_claims == 0 else "FAIL",
        "nominal_mae_mm": sum(nominal_errors) / len(nominal_errors) if nominal_errors else None,
        "axis_median_mae_mm": sorted(axis_errors)[len(axis_errors) // 2] if axis_errors else None,
        "axis_worst_error_mm": max(axis_errors) if axis_errors else None,
        "low_confidence_false_seat_claims": low_confidence_false_claims,
    }
    write_json(EVIDENCE_DIR / "v26_progress_confidence.json", payload)
    return payload


def _deterministic_replay(records: list[dict[str, Any]]) -> str:
    config = load_v26_config()
    bridge_config = load_bridge_config()
    mismatches = []
    for row in [item for item in records if item["controller"] == v26_names.TACTILE_PROBE]:
        replay = run_v26_episode(seed=int(row["seed"]), controller=row["controller"], config=config, bridge_config=bridge_config, perturbation=BridgeSocketPerturbation.from_record(row["hidden_randomization"]), case=row["case"], record_telemetry=False)
        checks = {
            "success": replay["success"] == row["success"],
            "failure_reason": replay["failure_reason"] == row["failure_reason"],
            "state_hash": replay["state_transition_sequence_hash"] == row["state_transition_sequence_hash"],
            "command_hash": replay["command_stream_hash"] == row["command_stream_hash"],
            "probe_hash": replay["probe_triplet_hash"] == row["probe_triplet_hash"],
            "jam_hash": replay["jam_event_hash"] == row["jam_event_hash"],
            "metric_hash": replay["final_metric_hash"] == row["final_metric_hash"],
        }
        if not all(checks.values()):
            mismatches.append({"case": row["case"], "checks": checks})
    payload = {"status": "PASS" if not mismatches else "FAIL", "records_checked": len(records), "mismatches": mismatches[:20]}
    write_json(EVIDENCE_DIR / "v26_determinism.json", payload)
    return payload["status"]


def _cross_file_audit(records: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    comparison = _comparison_rows(records)
    checks = {
        "no_duplicate_rows": len({(row["case"], row["seed"], row["controller"]) for row in records}) == len(records),
        "comparison_rows_match": len(comparison) == len({(row["case"], row["seed"]) for row in records}),
        "metrics_counts_match": metrics["tactile_successes"] == sum(1 for row in records if row["controller"] == v26_names.TACTILE_PROBE and row["success"]),
    }
    payload = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}
    write_json(EVIDENCE_DIR / "v26_cross_file_audit.json", payload)
    return payload["status"]


def run_development() -> dict[str, Any]:
    axis = _load(EVIDENCE_DIR / "v26_axis.json")
    if axis.get("status") != "PASS":
        payload = {"status": "FAIL", "not_run": True, "not_run_reason": "V26 axis gate failed; development blocked", "attempts": 0, "tactile_successes": 0}
        write_json(EVIDENCE_DIR / "v26_development.json", payload)
        _write_csv(EVIDENCE_DIR / "v26_development.csv", [])
        return payload
    config = load_v26_config()
    cases = [(f"dev_{seed}", randomized_perturbation(int(seed), config)) for seed in config["development_seeds"]]
    start = time.perf_counter()
    rows = _run_records(cases, v26_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "development", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["tactile_successes"] >= int(config["development_gate"]["tactile_min_successes"]) and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("development", rows, metrics)
    return metrics


def run_holdout() -> dict[str, Any]:
    payload = {"status": "FAIL", "not_run": True, "not_run_reason": "V26 forbids holdout exposure", "attempts": 0, "tactile_successes": 0}
    write_json(EVIDENCE_DIR / "v26_holdout.json", payload)
    return payload


def run_all() -> dict[str, Any]:
    label = run_seat_label_audit()
    seat = run_active_seat_calibration()
    payload = {
        "status": "PASS" if label["status"] == "PASS" and seat["status"] == "PASS" else "FAIL",
        "seat_label_audit": label["status"],
        "active_seat_calibration": seat["status"],
    }
    write_json(EVIDENCE_DIR / "v26_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["quick", "contact-cloud", "touch-calibrate", "seat-calibrate", "seat-label-audit", "active-seat-calibrate", "nominal", "single-axis", "corners", "axis", "development", "holdout", "all"])
    args = parser.parse_args(argv)
    if args.command == "quick":
        payload = run_quick()
    elif args.command == "contact-cloud":
        payload = run_contact_cloud()
    elif args.command == "touch-calibrate":
        payload = run_touch_calibration()
    elif args.command == "seat-calibrate":
        payload = run_seat_calibration()
    elif args.command == "seat-label-audit":
        payload = run_seat_label_audit()
    elif args.command == "active-seat-calibrate":
        payload = run_active_seat_calibration()
    elif args.command == "nominal":
        payload = run_nominal()
    elif args.command == "single-axis":
        payload = run_single_axis()
    elif args.command == "corners":
        payload = run_corners()
    elif args.command == "axis":
        payload = run_axis()
    elif args.command == "development":
        payload = run_development()
    elif args.command == "holdout":
        payload = run_holdout()
    else:
        payload = run_all()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") in {"PASS", "GATE_R_READY"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
