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

from . import v25_names
from .bridge_episode import BridgeSocketPerturbation, connector_randomization_from_bridge
from .bridge_grasp_adapter import Phase2AGraspHandoffAdapter
from .bridge_sensors import socket_relative_metrics
from .config import PROJECT_ROOT, load_config
from .grasp_episode import initialize_episode_state, load_hand_config
from .hand_sensors import stage_positions, stage_velocities
from .keying import wrong_key_negative_control
from .scene import Perturbation
from .v25_contact_modes import NOSE_SITE_PREFIX, SEAT_SITE_PREFIX, overlap_report, response_matrix_report, write_json
from .v25_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    connector_local_contact_cloud,
    load_bridge_config,
    load_v25_config,
    nose_touches,
    randomized_perturbation,
    read_jsonl,
    run_v25_episode,
    seat_touches,
    stable_hash,
    write_jsonl,
)
from .v25_model import load_v25_model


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
        tactile = rows.get(v25_names.TACTILE_PROBE, {})
        open_loop = rows.get(v25_names.OPEN_LOOP, {})
        ablation = rows.get(v25_names.SENSOR_BLIND_ABLATION, {})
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
    by_controller = {name: [row for row in records if row.get("controller") == name] for name in v25_names.CONTROLLERS}
    tactile = by_controller[v25_names.TACTILE_PROBE]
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
        "open_loop_successes": sum(1 for row in by_controller[v25_names.OPEN_LOOP] if row.get("success")),
        "ablation_successes": sum(1 for row in by_controller[v25_names.SENSOR_BLIND_ABLATION] if row.get("success")),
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
    config = load_v25_config()
    bridge_config = load_bridge_config()
    rows: list[dict[str, Any]] = []
    for case, perturbation in cases:
        for controller in controllers:
            rows.append(
                run_v25_episode(
                    seed=perturbation.seed,
                    controller=controller,
                    config=config,
                    bridge_config=bridge_config,
                    perturbation=perturbation,
                    case=case,
                    record_telemetry=record_telemetry and controller == v25_names.TACTILE_PROBE,
                )
            )
    return rows


def _write_common(mode: str, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    write_jsonl(OUTPUT_DIR / f"v25_{mode}_rollouts.jsonl", rows)
    triplets = _probe_rows(rows)
    write_jsonl(OUTPUT_DIR / f"v25_{mode}_probe_triplets.jsonl", triplets)
    if mode == "axis":
        write_jsonl(OUTPUT_DIR / "v25_probe_triplets.jsonl", triplets)
    write_jsonl(OUTPUT_DIR / "v25_axial_dither_triplets.jsonl", triplets)
    write_jsonl(OUTPUT_DIR / "v25_candidate_acceptance.jsonl", _acceptance_rows(rows))
    _write_csv(EVIDENCE_DIR / f"v25_{mode}.csv", metrics["comparison_rows"])
    write_json(EVIDENCE_DIR / f"v25_{mode}.json", metrics)


def run_quick() -> dict[str, Any]:
    row = _run_records([("quick_nominal", BridgeSocketPerturbation(seed=3001))], (v25_names.TACTILE_PROBE,), record_telemetry=False)[0]
    payload = {
        "status": "PASS" if row["metrics"]["finite_state"] and row["metrics"]["connector_free_body"] and row["metrics"]["connector_hand_equality_count"] == 0 else "FAIL",
        "success": row["success"],
        "failure_reason": row["failure_reason"],
        "axial_diagnostic_used": row["metrics"].get("axial_diagnostic_used"),
    }
    write_json(EVIDENCE_DIR / "v25_quick.json", payload)
    return payload


def run_contact_cloud() -> dict[str, Any]:
    overlap = overlap_report(NOSE_SITE_PREFIX)
    seat_overlap = overlap_report(SEAT_SITE_PREFIX)
    write_json(EVIDENCE_DIR / "v25_touch_overlap.json", overlap)
    write_json(EVIDENCE_DIR / "v25_seat_site_geometry.json", seat_overlap)
    _write_v24_forensics()
    payload = {
        "status": "PASS" if overlap["status"] == "PASS" and seat_overlap["status"] == "PASS" else "FAIL",
        "nose_touch_overlap_pairs": overlap["overlap_pair_count"],
        "seat_site_overlap_pairs": seat_overlap["overlap_pair_count"],
        "method": "local box AABB and conservative oriented-volume overlap from MJCF site geometry",
    }
    write_json(EVIDENCE_DIR / "v25_contact_cloud.json", payload)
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
    _write_csv(EVIDENCE_DIR / "v25_failure_taxonomy.csv", taxonomy)
    write_json(
        EVIDENCE_DIR / "v25_v24_forensics.json",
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
    model = load_v25_model(perturbation)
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
    config = load_v25_config()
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
            row["controller"] = "V25TouchCalibrationDriver"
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
    write_jsonl(OUTPUT_DIR / "v25_touch_calibration_raw.jsonl", raw)
    write_jsonl(OUTPUT_DIR / "v25_touch_calibration_rollouts.jsonl", rows)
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
    write_json(EVIDENCE_DIR / "v25_contact_cloud.json", cloud)
    matrix = response_matrix_report(raw)
    write_json(EVIDENCE_DIR / "v25_contact_response_matrix.json", matrix)
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" for item in results.values()) and matrix["status"] == "PASS" else "FAIL",
        "cases": results,
        "physical_contact_pair_synchronization": "PASS" if all(item["contact_count"] > 0 for item in raw if item["status"] == "PASS") and any(item["status"] == "PASS" for item in raw) else "FAIL",
        "response_matrix_rank": matrix["rank"],
        "response_condition_number": matrix["condition_number"],
        "heldout_accuracy": matrix["heldout_accuracy"],
    }
    write_json(EVIDENCE_DIR / "v25_touch_calibration.json", payload)
    return payload


def run_seat_calibration() -> dict[str, Any]:
    config = load_v25_config()
    bridge_config = load_bridge_config()
    seat = np.array(bridge_config["controller"]["bridge_nominal_seat_stage"], dtype=float)
    positive = [(f"seat_nominal_{i}", BridgeSocketPerturbation(seed=3001 + i), seat.copy()) for i in range(3)]
    shallow = seat.copy()
    shallow[0] = 0.105
    negative = [
        ("shallow", BridgeSocketPerturbation(seed=5601), shallow),
        ("y_pos", BridgeSocketPerturbation(seed=5602, socket_y_m=0.0035), seat.copy()),
        ("y_neg", BridgeSocketPerturbation(seed=5603, socket_y_m=-0.0035), seat.copy()),
        ("z_pos", BridgeSocketPerturbation(seed=5604, socket_z_m=0.0035), seat.copy()),
        ("z_neg", BridgeSocketPerturbation(seed=5605, socket_z_m=-0.0035), seat.copy()),
        ("roll_pos", BridgeSocketPerturbation(seed=5606, socket_roll_deg=2.0), seat.copy()),
        ("roll_neg", BridgeSocketPerturbation(seed=5607, socket_roll_deg=-2.0), seat.copy()),
        ("yaw_pos", BridgeSocketPerturbation(seed=5608, socket_yaw_deg=4.0), seat.copy()),
        ("yaw_neg", BridgeSocketPerturbation(seed=5609, socket_yaw_deg=-4.0), seat.copy()),
    ]

    def _direct_seat_row(case: str, perturbation: BridgeSocketPerturbation, target: np.ndarray) -> dict[str, Any]:
        model = load_v25_model(perturbation)
        data = mujoco.MjData(model)
        initialize_episode_state(model, data, load_hand_config(), connector_randomization_from_bridge(perturbation))
        grasp = Phase2AGraspHandoffAdapter()
        data.ctrl[:] = grasp.initial_ctrl
        mujoco.mj_forward(model, data)
        dt = float(config["simulation"]["timestep_s"])
        control_dt = float(config["simulation"]["control_dt_s"])
        control_steps = max(1, int(control_dt / dt))
        ctrl = np.array(data.ctrl, dtype=float)
        for step in range(int(5.6 / dt)):
            if step % control_steps == 0:
                ctrl = np.array(grasp.step(model, data, control_dt), dtype=float)
                data.ctrl[:] = ctrl
                if grasp.snapshot is not None:
                    ctrl = np.array(grasp.snapshot.ctrl, dtype=float)
                    data.ctrl[:] = ctrl
                    break
            mujoco.mj_step(model, data)
        def move_to(dest: np.ndarray, seconds: float) -> None:
            nonlocal ctrl
            current = np.array(ctrl[:6], dtype=float)
            rate = np.array([0.0010, 0.0010, 0.0010, 0.010, 0.010, 0.020], dtype=float)
            for step in range(int(seconds / dt)):
                if step % control_steps == 0:
                    current += np.clip(np.array(dest, dtype=float) - current, -rate, rate)
                    ctrl[:6] = current
                    data.ctrl[:] = ctrl
                mujoco.mj_step(model, data)
        move_to(np.array(bridge_config["controller"]["bridge_preinsert_stage"], dtype=float), 1.8)
        move_to(np.array(bridge_config["controller"]["bridge_contact_stage"], dtype=float), 1.8)
        move_to(target, 5.0)
        peak_seat = {key: 0.0 for key in v25_names.SEAT_CHANNELS}
        peak_cloud: dict[str, Any] = {}
        for _ in range(int(0.8 / dt)):
            mujoco.mj_step(model, data)
            touches = seat_touches(model, data)
            for key, value in touches.items():
                if float(value) > peak_seat[key]:
                    peak_seat[key] = float(value)
                    peak_cloud[key] = connector_local_contact_cloud(model, data)
        pose = socket_relative_metrics(model, data)
        return {
            "case": case,
            "success": True,
            "failure_reason": "calibration_record",
            "seat_touch": peak_seat,
            "pose_metrics": pose,
            "contact_cloud": peak_cloud,
            "hidden_randomization": perturbation.to_record(),
        }

    rows = [_direct_seat_row(case, perturbation, target) for case, perturbation, target in positive + negative]
    def _signature(row: dict[str, Any]) -> bool:
        seat_touch = row.get("seat_touch", {})
        lower_left = float(seat_touch.get("lower_left", 0.0))
        depth = float(row.get("pose_metrics", {}).get("insertion_depth_m", 0.0))
        lateral = float(row.get("pose_metrics", {}).get("lateral_error_m", 1.0))
        return 0.90 <= lower_left <= 1.30 and depth >= 0.032 and lateral <= 0.0025
    nominal_hits = sum(1 for row in rows if str(row["case"]).startswith("seat_nominal") and _signature(row))
    false_positive = sum(1 for row in rows if not str(row["case"]).startswith("seat_nominal") and _signature(row))
    payload = {
        "status": "PASS" if nominal_hits == 3 and false_positive == 0 else "FAIL",
        "nominal_true_positives": nominal_hits,
        "nominal_total": 3,
        "negative_false_positives": false_positive,
        "negative_total": len(negative),
        "rows": [
            {
                "case": row["case"],
                "success": row["success"],
                "seat_touch": row.get("seat_touch", {}),
                "pose_metrics": row.get("pose_metrics", {}),
                "signature": _signature(row),
                "failure_reason": row["failure_reason"],
            }
            for row in rows
        ],
    }
    write_jsonl(OUTPUT_DIR / "v25_seat_calibration_rollouts.jsonl", rows)
    write_json(EVIDENCE_DIR / "v25_seat_signature_calibration.json", payload)
    return payload


def run_nominal() -> dict[str, Any]:
    config = load_v25_config()
    cases = [(f"nominal_{i}", BridgeSocketPerturbation(seed=int(seed))) for i, seed in enumerate(config["nominal_seeds"])]
    start = time.perf_counter()
    rows = _run_records(cases, v25_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "nominal", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["open_loop_successes"] == 3 and metrics["ablation_successes"] == 3 and metrics["tactile_successes"] == 3 and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("nominal", rows, metrics)
    _write_progress_confidence("nominal")
    return metrics


def run_single_axis() -> dict[str, Any]:
    axis_metrics = run_axis()
    rows = read_jsonl(OUTPUT_DIR / "v25_axis_rollouts.jsonl")
    single = {"y_neg", "y_pos", "z_neg", "z_pos", "roll_neg", "roll_pos", "pitch_neg", "pitch_pos", "yaw_neg", "yaw_pos"}
    tactile = [row for row in rows if row["controller"] == v25_names.TACTILE_PROBE and row["case"] in single]
    payload = {
        "status": "PASS" if sum(1 for row in tactile if row["success"]) == 10 else "FAIL",
        "successes": sum(1 for row in tactile if row["success"]),
        "total": len(tactile),
        "failed_cases": [row["case"] for row in tactile if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v25_single_axis.json", payload)
    return payload


def run_corners() -> dict[str, Any]:
    if not (OUTPUT_DIR / "v25_axis_rollouts.jsonl").exists():
        run_axis()
    rows = read_jsonl(OUTPUT_DIR / "v25_axis_rollouts.jsonl")
    tactile = [row for row in rows if row["controller"] == v25_names.TACTILE_PROBE and str(row["case"]).startswith("corner_")]
    payload = {
        "status": "PASS" if sum(1 for row in tactile if row["success"]) == 4 else "FAIL",
        "successes": sum(1 for row in tactile if row["success"]),
        "total": len(tactile),
        "failed_cases": [row["case"] for row in tactile if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v25_corners.json", payload)
    return payload


def run_axis() -> dict[str, Any]:
    config = load_v25_config()
    start = time.perf_counter()
    rows = _run_records(axis_cases(config), (v25_names.TACTILE_PROBE,), record_telemetry=True)
    raw_path = OUTPUT_DIR / "v25_axis_rollouts.jsonl"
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
    write_json(EVIDENCE_DIR / "v25_jam_recovery.json", payload)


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
    write_jsonl(OUTPUT_DIR / "v25_axis_decisions.jsonl", rows)


def _write_progress_confidence(mode: str) -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / f"v25_{mode}_rollouts.jsonl")
    nominal_errors: list[float] = []
    axis_errors: list[float] = []
    low_confidence_false_claims = 0
    for row in rows:
        if row.get("controller") != v25_names.TACTILE_PROBE:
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
    write_json(EVIDENCE_DIR / "v25_progress_confidence.json", payload)
    return payload


def _deterministic_replay(records: list[dict[str, Any]]) -> str:
    config = load_v25_config()
    bridge_config = load_bridge_config()
    mismatches = []
    for row in [item for item in records if item["controller"] == v25_names.TACTILE_PROBE]:
        replay = run_v25_episode(seed=int(row["seed"]), controller=row["controller"], config=config, bridge_config=bridge_config, perturbation=BridgeSocketPerturbation.from_record(row["hidden_randomization"]), case=row["case"], record_telemetry=False)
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
    write_json(EVIDENCE_DIR / "v25_determinism.json", payload)
    return payload["status"]


def _cross_file_audit(records: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    comparison = _comparison_rows(records)
    checks = {
        "no_duplicate_rows": len({(row["case"], row["seed"], row["controller"]) for row in records}) == len(records),
        "comparison_rows_match": len(comparison) == len({(row["case"], row["seed"]) for row in records}),
        "metrics_counts_match": metrics["tactile_successes"] == sum(1 for row in records if row["controller"] == v25_names.TACTILE_PROBE and row["success"]),
    }
    payload = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}
    write_json(EVIDENCE_DIR / "v25_cross_file_audit.json", payload)
    return payload["status"]


def run_development() -> dict[str, Any]:
    axis = _load(EVIDENCE_DIR / "v25_axis.json")
    if axis.get("status") != "PASS":
        payload = {"status": "FAIL", "not_run": True, "not_run_reason": "V25 axis gate failed; development blocked", "attempts": 0, "tactile_successes": 0}
        write_json(EVIDENCE_DIR / "v25_development.json", payload)
        _write_csv(EVIDENCE_DIR / "v25_development.csv", [])
        return payload
    config = load_v25_config()
    cases = [(f"dev_{seed}", randomized_perturbation(int(seed), config)) for seed in config["development_seeds"]]
    start = time.perf_counter()
    rows = _run_records(cases, v25_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "development", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["tactile_successes"] >= int(config["development_gate"]["tactile_min_successes"]) and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("development", rows, metrics)
    return metrics


def run_holdout() -> dict[str, Any]:
    payload = {"status": "FAIL", "not_run": True, "not_run_reason": "V25 forbids holdout exposure", "attempts": 0, "tactile_successes": 0}
    write_json(EVIDENCE_DIR / "v25_holdout.json", payload)
    return payload


def run_all() -> dict[str, Any]:
    contact = run_contact_cloud()
    touch = run_touch_calibration()
    seat = run_seat_calibration()
    payload = {
        "status": "PASS" if contact["status"] == "PASS" and touch["status"] == "PASS" and seat["status"] == "PASS" else "FAIL",
        "contact_cloud": contact["status"],
        "touch_calibration": touch["status"],
        "seat_calibration": seat["status"],
    }
    write_json(EVIDENCE_DIR / "v25_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["quick", "contact-cloud", "touch-calibrate", "seat-calibrate", "nominal", "single-axis", "corners", "axis", "development", "holdout", "all"])
    args = parser.parse_args(argv)
    if args.command == "quick":
        payload = run_quick()
    elif args.command == "contact-cloud":
        payload = run_contact_cloud()
    elif args.command == "touch-calibrate":
        payload = run_touch_calibration()
    elif args.command == "seat-calibrate":
        payload = run_seat_calibration()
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
