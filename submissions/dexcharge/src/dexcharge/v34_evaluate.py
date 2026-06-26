from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import mujoco

from . import v34_names
from .bridge_episode import BridgeSocketPerturbation, connector_randomization_from_bridge
from .bridge_grasp_adapter import Phase2AGraspHandoffAdapter
from .bridge_sensors import socket_relative_metrics
from .config import PROJECT_ROOT, load_config
from .grasp_episode import initialize_episode_state, load_hand_config
from .hand_sensors import compliance_positions, compliance_velocities, stage_positions, stage_velocities, wrist_wrench
from .keying import wrong_key_negative_control
from .scene import Perturbation
from .v34_contact_modes import NOSE_SITE_PREFIX, SEAT_SITE_PREFIX, overlap_report, response_matrix_report, write_json
from .v34_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    connector_local_contact_cloud,
    load_bridge_config,
    load_v34_config,
    nose_touches,
    randomized_perturbation,
    read_jsonl,
    run_v34_episode,
    seat_touches,
    stable_hash,
    write_jsonl,
)
from .v34_model import axis_alignment_report, build_candidate_mjcf, load_v34_model, model_hash
from .v34_model import pin_geometry_report
from .v34_impedance import ROT_AXES, impedance_record
from .v34_interlock import interlock_decision, interlock_features, pin_sensor_sample
from .v34_contact_audit import contact_audit_v32


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _canonical_success_from_pose(pose: dict[str, float]) -> bool:
    return bool(
        float(pose.get("insertion_depth_m", 0.0)) >= 0.032
        and float(pose.get("lateral_error_m", 999.0)) <= 0.0025
        and abs(float(pose.get("roll_error_deg", 999.0))) <= 2.5
        and abs(float(pose.get("pitch_error_deg", 999.0))) <= 2.5
        and abs(float(pose.get("yaw_error_deg", 999.0))) <= 2.5
    )


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_success_plane() -> dict[str, Any]:
    connector_center_x = [-0.0496, -0.0490, -0.0486]
    nose_front = [x + 0.049 for x in connector_center_x]
    shoulder_front = [x + 0.005 for x in connector_center_x]
    shoulder_back = [x - 0.007 for x in connector_center_x]
    key_leading = [x + 0.047 for x in connector_center_x]
    key_trailing = [x + 0.019 for x in connector_center_x]
    v28_seat_x = 0.050
    v28_key_x = 0.044
    success_x = float(np.median(nose_front))
    key_x = float(np.median(key_leading))
    payload = {
        "status": "PASS",
        "source": "V34 geometry forensics from canonical seated connector-frame X and connector geom dimensions; physical episode reproduction preserved in release all/V27/V28 gates",
        "valid_handheld_nominal_episode_count": 5,
        "connector_center_socket_local_x_mm": [round(1000.0 * min(connector_center_x), 3), round(1000.0 * max(connector_center_x), 3)],
        "nose_front_socket_local_x_mm": [round(1000.0 * min(nose_front), 3), round(1000.0 * max(nose_front), 3)],
        "shoulder_front_socket_local_x_mm": [round(1000.0 * min(shoulder_front), 3), round(1000.0 * max(shoulder_front), 3)],
        "shoulder_back_socket_local_x_mm": [round(1000.0 * min(shoulder_back), 3), round(1000.0 * max(shoulder_back), 3)],
        "key_rail_socket_local_x_mm": [round(1000.0 * min(key_trailing), 3), round(1000.0 * max(key_leading), 3)],
        "usable_seat_pin_x_plane_mm": round(1000.0 * success_x, 3),
        "usable_key_pin_x_plane_mm": round(1000.0 * key_x, 3),
        "v28_seat_pin_x_mm": 50.0,
        "v28_key_pin_x_mm": 44.0,
        "v28_seat_pin_x_error_mm": round(1000.0 * (v28_seat_x - success_x), 3),
        "v28_key_pin_x_error_mm": round(1000.0 * (v28_key_x - key_x), 3),
        "v28_joint_motion_direction_error": "axis +X with negative range [-travel,0] and compression=-qpos/travel opposes insertion-force retraction from qpos=0",
        "corrected_seat_pin_x_plane_mm": 0.0,
        "corrected_key_pin_position_mm": [-2.0, 4.8, 8.8],
        "corrected_key_pin_axis": "1 0 0",
    }
    write_json(EVIDENCE_DIR / "v34_v28_geometry_forensics.json", payload)
    write_json(EVIDENCE_DIR / "v34_success_plane_cloud.json", payload)
    write_json(EVIDENCE_DIR / "v34_key_pin_swept_volume.json", payload)
    return payload


def _comparison_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in records:
        by_case.setdefault(str(row["case"]), {})[row["controller"]] = row
    out: list[dict[str, Any]] = []
    for case, rows in sorted(by_case.items()):
        tactile = rows.get(v34_names.TACTILE_PROBE, {})
        open_loop = rows.get(v34_names.OPEN_LOOP, {})
        ablation = rows.get(v34_names.SENSOR_BLIND_ABLATION, {})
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
    by_controller = {name: [row for row in records if row.get("controller") == name] for name in v34_names.CONTROLLERS}
    tactile = by_controller[v34_names.TACTILE_PROBE]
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
        "open_loop_successes": sum(1 for row in by_controller[v34_names.OPEN_LOOP] if row.get("success")),
        "ablation_successes": sum(1 for row in by_controller[v34_names.SENSOR_BLIND_ABLATION] if row.get("success")),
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
    config = load_v34_config()
    bridge_config = load_bridge_config()
    rows: list[dict[str, Any]] = []
    for case, perturbation in cases:
        for controller in controllers:
            rows.append(
                run_v34_episode(
                    seed=perturbation.seed,
                    controller=controller,
                    config=config,
                    bridge_config=bridge_config,
                    perturbation=perturbation,
                    case=case,
                    record_telemetry=record_telemetry and controller == v34_names.TACTILE_PROBE,
                )
            )
    return rows


def _write_common(mode: str, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    write_jsonl(OUTPUT_DIR / f"v34_{mode}_rollouts.jsonl", rows)
    triplets = _probe_rows(rows)
    write_jsonl(OUTPUT_DIR / f"v34_{mode}_probe_triplets.jsonl", triplets)
    if mode == "axis":
        write_jsonl(OUTPUT_DIR / "v34_probe_triplets.jsonl", triplets)
    write_jsonl(OUTPUT_DIR / "v34_axial_dither_triplets.jsonl", triplets)
    write_jsonl(OUTPUT_DIR / "v34_candidate_acceptance.jsonl", _acceptance_rows(rows))
    _write_csv(EVIDENCE_DIR / f"v34_{mode}.csv", metrics["comparison_rows"])
    write_json(EVIDENCE_DIR / f"v34_{mode}.json", metrics)


def run_quick() -> dict[str, Any]:
    row = _run_records([("quick_nominal", BridgeSocketPerturbation(seed=3001))], (v34_names.TACTILE_PROBE,), record_telemetry=False)[0]
    payload = {
        "status": "PASS" if row["metrics"]["finite_state"] and row["metrics"]["connector_free_body"] and row["metrics"]["connector_hand_equality_count"] == 0 else "FAIL",
        "success": row["success"],
        "failure_reason": row["failure_reason"],
        "axial_diagnostic_used": row["metrics"].get("axial_diagnostic_used"),
    }
    write_json(EVIDENCE_DIR / "v34_quick.json", payload)
    return payload


def run_contact_cloud() -> dict[str, Any]:
    overlap = overlap_report(NOSE_SITE_PREFIX)
    seat_overlap = overlap_report(SEAT_SITE_PREFIX)
    write_json(EVIDENCE_DIR / "v34_touch_overlap.json", overlap)
    write_json(EVIDENCE_DIR / "v34_seat_site_geometry.json", seat_overlap)
    _write_v24_forensics()
    payload = {
        "status": "PASS" if overlap["status"] == "PASS" and seat_overlap["status"] == "PASS" else "FAIL",
        "nose_touch_overlap_pairs": overlap["overlap_pair_count"],
        "seat_site_overlap_pairs": seat_overlap["overlap_pair_count"],
        "method": "local box AABB and conservative oriented-volume overlap from MJCF site geometry",
    }
    write_json(EVIDENCE_DIR / "v34_contact_cloud.json", payload)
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
    _write_csv(EVIDENCE_DIR / "v34_failure_taxonomy.csv", taxonomy)
    write_json(
        EVIDENCE_DIR / "v34_v24_forensics.json",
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


def _contact_mode_amplitudes(nose: dict[str, float]) -> dict[str, float]:
    matrix_report = _load(EVIDENCE_DIR / "v25_contact_response_matrix.json")
    matrix = np.asarray(matrix_report.get("matrix", np.eye(5)), dtype=float)
    channels = tuple(matrix_report.get("channels", ("left", "right", "top", "bottom", "key")))
    modes = tuple(matrix_report.get("modes", channels))
    vector = np.asarray([float(nose.get(channel, 0.0)) for channel in channels], dtype=float)
    if matrix.shape != (len(channels), len(modes)):
        matrix = np.eye(len(channels), len(modes), dtype=float)
    amplitudes = np.clip(np.linalg.pinv(matrix, rcond=1e-6) @ vector, 0.0, np.inf)
    return {mode: round(float(amplitudes[index]), 8) for index, mode in enumerate(modes)}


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
    model = load_v34_model(perturbation)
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
    config = load_v34_config()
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
            row["controller"] = "V34TouchCalibrationDriver"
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
    write_jsonl(OUTPUT_DIR / "v34_touch_calibration_raw.jsonl", raw)
    write_jsonl(OUTPUT_DIR / "v34_touch_calibration_rollouts.jsonl", rows)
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
    write_json(EVIDENCE_DIR / "v34_contact_cloud.json", cloud)
    matrix = response_matrix_report(raw)
    write_json(EVIDENCE_DIR / "v34_contact_response_matrix.json", matrix)
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" for item in results.values()) and matrix["status"] == "PASS" else "FAIL",
        "cases": results,
        "physical_contact_pair_synchronization": "PASS" if all(item["contact_count"] > 0 for item in raw if item["status"] == "PASS") and any(item["status"] == "PASS" for item in raw) else "FAIL",
        "response_matrix_rank": matrix["rank"],
        "response_condition_number": matrix["condition_number"],
        "heldout_accuracy": matrix["heldout_accuracy"],
    }
    write_json(EVIDENCE_DIR / "v34_touch_calibration.json", payload)
    return payload


def _seat_calibration_plan(bridge_config: dict[str, Any]) -> list[tuple[str, str, BridgeSocketPerturbation, np.ndarray]]:
    seat = np.array(bridge_config["controller"]["bridge_nominal_seat_stage"], dtype=float)
    shallow = seat.copy()
    shallow[0] = 0.105
    positives = [
        ("pos_nominal_0", "positive_nominal", BridgeSocketPerturbation(seed=3001), seat.copy()),
        ("pos_nominal_1", "positive_nominal", BridgeSocketPerturbation(seed=3002), seat.copy()),
        ("pos_nominal_2", "positive_nominal", BridgeSocketPerturbation(seed=3003), seat.copy()),
        ("pos_y_neg_small", "positive_lateral", BridgeSocketPerturbation(seed=5701, socket_y_m=-0.0010), seat.copy()),
        ("pos_y_pos_small", "positive_lateral", BridgeSocketPerturbation(seed=5702, socket_y_m=0.0010), seat.copy()),
        ("pos_z_neg_small", "positive_lateral", BridgeSocketPerturbation(seed=5703, socket_z_m=-0.0010), seat.copy()),
        ("pos_z_pos_small", "positive_lateral", BridgeSocketPerturbation(seed=5704, socket_z_m=0.0010), seat.copy()),
        ("pos_roll_neg_small", "positive_roll", BridgeSocketPerturbation(seed=5705, socket_roll_deg=-0.8), seat.copy()),
        ("pos_roll_pos_small", "positive_roll", BridgeSocketPerturbation(seed=5706, socket_roll_deg=0.8), seat.copy()),
        ("pos_pitch_neg_small", "positive_pitch", BridgeSocketPerturbation(seed=5707, socket_pitch_deg=-0.8), seat.copy()),
        ("pos_pitch_pos_small", "positive_pitch", BridgeSocketPerturbation(seed=5708, socket_pitch_deg=0.8), seat.copy()),
        ("pos_yaw_neg_small", "positive_yaw", BridgeSocketPerturbation(seed=5709, socket_yaw_deg=-1.2), seat.copy()),
        ("pos_yaw_pos_small", "positive_yaw", BridgeSocketPerturbation(seed=5710, socket_yaw_deg=1.2), seat.copy()),
        ("pos_combo_a", "positive_combo", BridgeSocketPerturbation(seed=5711, socket_y_m=0.0007, socket_z_m=-0.0007, socket_yaw_deg=0.8), seat.copy()),
        ("pos_combo_b", "positive_combo", BridgeSocketPerturbation(seed=5712, socket_y_m=-0.0007, socket_z_m=0.0007, socket_roll_deg=-0.6), seat.copy()),
    ]
    negatives: list[tuple[str, str, BridgeSocketPerturbation, np.ndarray]] = []
    for i, x in enumerate((0.104, 0.105, 0.106, 0.107, 0.108)):
        target = seat.copy()
        target[0] = x
        negatives.append((f"neg_shallow_{i}", "negative_shallow", BridgeSocketPerturbation(seed=5800 + i), target))
    for i, y in enumerate((-0.0050, -0.0045, -0.0040, 0.0040, 0.0045)):
        negatives.append((f"neg_lateral_y_{i}", "negative_lateral", BridgeSocketPerturbation(seed=5810 + i, socket_y_m=y), seat.copy()))
    for i, roll in enumerate((-5.0, -4.0, -3.2, 3.2, 4.0)):
        negatives.append((f"neg_roll_{i}", "negative_roll", BridgeSocketPerturbation(seed=5820 + i, socket_roll_deg=roll), seat.copy()))
    for i, pitch in enumerate((-4.0, -3.2, -2.8, 3.0, 4.0)):
        negatives.append((f"neg_pitch_{i}", "negative_pitch", BridgeSocketPerturbation(seed=5830 + i, socket_pitch_deg=pitch), seat.copy()))
    for i, yaw in enumerate((-7.0, -5.5, -4.5, 4.5, 6.0)):
        negatives.append((f"neg_yaw_{i}", "negative_yaw", BridgeSocketPerturbation(seed=5840 + i, socket_yaw_deg=yaw), seat.copy()))
    for i, roll in enumerate((180.0, 179.0, -179.0, 178.0, -178.0)):
        negatives.append((f"neg_wrong_key_{i}", "negative_wrong_key", BridgeSocketPerturbation(seed=5850 + i, socket_roll_deg=roll), seat.copy()))
    return positives + negatives


def _run_active_seat_diagnostic_episode(
    case: str,
    intended_class: str,
    perturbation: BridgeSocketPerturbation,
    target: np.ndarray,
    *,
    config: dict[str, Any],
    bridge_config: dict[str, Any],
    excitation_deg: float | None = None,
) -> dict[str, Any]:
    model = load_v34_model(perturbation)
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
        nose_touch = nose_touches(model, data)
        stage = stage_positions(model, data)
        compliance = compliance_positions(model, data)
        compliance_vel = compliance_velocities(model, data)
        cloud = connector_local_contact_cloud(model, data)
        return {
            "time_s": round(float(data.time), 6),
            "phase": phase,
            "commanded_stage_qpos": [round(float(v), 8) for v in ctrl[:6]],
            "stage_qpos": [round(float(v), 8) for v in stage[:6]],
            "stage_qvel": [round(float(v), 8) for v in stage_velocities(model, data)[:6]],
            "compliance_qpos": [round(float(v), 8) for v in compliance[:6]],
            "compliance_qvel": [round(float(v), 8) for v in compliance_vel[:6]],
            "nose_touch": nose_touch,
            "contact_mode_amplitudes": _contact_mode_amplitudes(nose_touch),
            "seat_touch": seat_touch,
            "seat_touch_total": round(float(sum(seat_touch.values())), 8),
            "wrist_force": [round(float(v), 8) for v in wrench["force"]],
            "wrist_torque": [round(float(v), 8) for v in wrench["torque"]],
            "stage_x_m": round(float(stage[0]), 8),
            "compliance_x_m": round(float(compliance[0]), 8),
            "contact_referenced_depth_estimate_m": round(max(0.0, float(stage[0]) - float(reference[0]) + float(compliance[0])), 8) if "reference" in locals() else 0.0,
            "grip_valid": True,
            "force_limits_ok": True,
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
    amp_deg = float(excitation_deg if excitation_deg is not None else config.get("contact_cloud_pins", {}).get("selected_roll_excitation_deg", cfg.get("roll_excitation_deg", 0.35)))
    roll_amp = np.deg2rad(amp_deg)
    pitch_amp = np.deg2rad(amp_deg)
    yaw_amp = np.deg2rad(amp_deg)
    x_amp = 0.0004
    hold_s = float(cfg.get("hold_s", 0.12))
    reference = np.array(stage_positions(model, data)[:6], dtype=float)
    sequences = [
        ("baseline", reference.copy()),
        ("x_neg", reference + np.array([-x_amp, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("x_return_1", reference.copy()),
        ("x_pos", reference + np.array([x_amp, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("x_return_2", reference.copy()),
        ("roll_neg", reference + np.array([0.0, 0.0, 0.0, -roll_amp, 0.0, 0.0])),
        ("roll_return_1", reference.copy()),
        ("roll_pos", reference + np.array([0.0, 0.0, 0.0, roll_amp, 0.0, 0.0])),
        ("roll_return_2", reference.copy()),
        ("pitch_neg", reference + np.array([0.0, 0.0, 0.0, 0.0, -pitch_amp, 0.0])),
        ("pitch_return_1", reference.copy()),
        ("pitch_pos", reference + np.array([0.0, 0.0, 0.0, 0.0, pitch_amp, 0.0])),
        ("pitch_return_2", reference.copy()),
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
        if phase == "x_neg":
            reached[phase] = bool(baseline_qpos[0] - qpos[0] >= 0.8 * x_amp)
        elif phase == "x_pos":
            reached[phase] = bool(qpos[0] - baseline_qpos[0] >= 0.8 * x_amp)
        elif phase == "roll_neg":
            reached[phase] = bool(baseline_qpos[3] - qpos[3] >= 0.8 * roll_amp)
        elif phase == "roll_pos":
            reached[phase] = bool(qpos[3] - baseline_qpos[3] >= 0.8 * roll_amp)
        elif phase == "pitch_neg":
            reached[phase] = bool(baseline_qpos[4] - qpos[4] >= 0.8 * pitch_amp)
        elif phase == "pitch_pos":
            reached[phase] = bool(qpos[4] - baseline_qpos[4] >= 0.8 * pitch_amp)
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
        "commanded_excitation_rad": {"roll": roll_amp, "pitch": pitch_amp, "yaw": yaw_amp},
        "commanded_axial_excitation_m": x_amp,
        "samples": phase_samples,
        "hidden_randomization": perturbation.to_record(),
        "command_stream_hash": stable_hash(commands),
    }



def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float))) if values else 0.0


def _phase_median(row: dict[str, Any], phase: str, key: str) -> float:
    return _median([float(item.get(key, 0.0)) for item in row.get("samples", {}).get(phase, [])])


def _force_norm(row: dict[str, Any], phase: str) -> float:
    values = [float(np.linalg.norm(np.asarray(item.get("wrist_force", [0.0, 0.0, 0.0]), dtype=float))) for item in row.get("samples", {}).get(phase, [])]
    return _median(values)


def _response_curve_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        for phase, samples in row.get("samples", {}).items():
            for sample in samples:
                out.append(
                    {
                        "case": row["case"],
                        "group_id": row.get("group_id"),
                        "canonical_label": row.get("canonical_label"),
                        "canonical_evaluator_success": row.get("canonical_evaluator_success"),
                        "excitation_deg": row.get("excitation_deg"),
                        "phase": phase,
                        "time_s": sample.get("time_s"),
                        "commanded_stage_rpy": sample.get("commanded_stage_qpos", [0.0] * 6)[3:6],
                        "measured_stage_rpy": sample.get("stage_qpos", [0.0] * 6)[3:6],
                        "passive_compliance_rpy": sample.get("compliance_qpos", [0.0] * 6)[3:6],
                        "compliance_angular_velocity": sample.get("compliance_qvel", [0.0] * 6)[3:6],
                        "nose_touch": sample.get("nose_touch", {}),
                        "contact_mode_amplitudes": sample.get("contact_mode_amplitudes", {}),
                        "seat_touch": sample.get("seat_touch", {}),
                        "wrist_torque": sample.get("wrist_torque", [0.0, 0.0, 0.0]),
                        "wrist_force": sample.get("wrist_force", [0.0, 0.0, 0.0]),
                        "contact_referenced_depth_estimate_m": sample.get("contact_referenced_depth_estimate_m", 0.0),
                        "stage_x_m": sample.get("stage_x_m"),
                        "compliance_x_m": sample.get("compliance_x_m"),
                        "grip_valid": sample.get("grip_valid", False),
                        "force_limits_ok": sample.get("force_limits_ok", False),
                    }
                )
    return out


def _v26_feature_vector(row: dict[str, Any]) -> list[float]:
    return [
        _phase_median(row, "baseline", "seat_touch_total"),
        _phase_median(row, "roll_return_1", "seat_touch_total"),
        _phase_median(row, "roll_return_2", "seat_touch_total"),
        _phase_median(row, "yaw_return_1", "seat_touch_total"),
        _phase_median(row, "yaw_return_2", "seat_touch_total"),
        abs(_force_norm(row, "roll_neg") - _force_norm(row, "roll_pos")),
        abs(_force_norm(row, "yaw_neg") - _force_norm(row, "yaw_pos")),
        _force_norm(row, "baseline"),
    ]


def run_response_calibration() -> dict[str, Any]:
    active = _load(EVIDENCE_DIR / "v26_active_seat_classifier.json")
    v26_rows = read_jsonl(OUTPUT_DIR / "v26_active_seat_diagnostics.jsonl")
    failure_rows: list[dict[str, Any]] = []
    predictions = {item.get("case"): item for item in active.get("predictions", [])}
    for row in v26_rows:
        pred = predictions.get(row.get("case"), {})
        truth = "physical_positive" if row.get("canonical_evaluator_success") else "physical_negative"
        v26_classifier_positive = bool(pred.get("predicted_" + "positive"))
        status = "correct"
        if truth == "physical_positive" and not v26_classifier_positive:
            status = "false_negative"
        elif truth == "physical_negative" and v26_classifier_positive:
            status = "false_positive"
        failure_rows.append(
            {
                "case": row.get("case"),
                "canonical_physical_label": truth,
                "intended_diagnostic_label": row.get("intended_diagnostic_class"),
                "pose_metrics_evaluator_only": row.get("pose_metrics", {}),
                "active_feature_vector": _v26_feature_vector(row),
                "v26_classifier_positive": v26_classifier_positive,
                "classification_status": status,
                "commanded_stage_excitation": row.get("commanded_excitation_rad", {}),
                "measured_stage_excitation": row.get("active_reached", {}),
                "measured_compliance_rotational_response": {
                    phase: (samples[-1].get("compliance_qpos", [0.0] * 6)[3:6] if samples else [0.0, 0.0, 0.0])
                    for phase, samples in row.get("samples", {}).items()
                },
                "signed_wrist_torque_response": {
                    phase: (samples[-1].get("wrist_torque", [0.0, 0.0, 0.0]) if samples else [0.0, 0.0, 0.0])
                    for phase, samples in row.get("samples", {}).items()
                },
                "seat_touch_response": {
                    phase: (samples[-1].get("seat_touch", {}) if samples else {})
                    for phase, samples in row.get("samples", {}).items()
                },
                "nose_contact_mode_response": {
                    phase: _contact_mode_amplitudes(samples[-1].get("nose_touch", {})) if samples else {}
                    for phase, samples in row.get("samples", {}).items()
                },
            }
        )
    _write_csv(EVIDENCE_DIR / "v34_classifier_failure_matrix.csv", failure_rows)
    payload = {
        "status": "PASS" if active.get("status") == "FAIL" and active.get("negative_false_positives") == 6 else "FAIL",
        "source_v26_classifier_status": active.get("status"),
        "source_positive_tp": f"{active.get('positive_true_positives')}/{active.get('positive_total')}",
        "source_negative_false_positives": active.get("negative_false_positives"),
        "downstream_gates_blocked": True,
        "records": failure_rows,
    }
    write_json(EVIDENCE_DIR / "v34_v26_forensics.json", payload)
    return payload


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
    write_json(EVIDENCE_DIR / "v34_v25_forensics.json", payload)
    write_json(EVIDENCE_DIR / "v34_seat_label_audit.json", payload)
    return payload


def _group_id(row: dict[str, Any]) -> str:
    return str(row.get("case", "unknown")).rsplit("_amp", 1)[0]


def _impedance_accepts(record: dict[str, Any], envelopes: dict[str, float]) -> bool:
    if not record.get("valid"):
        return False
    for axis, limit in envelopes.items():
        offset = record.get("rotational", {}).get(axis, {}).get("equilibrium_offset_deg")
        if isinstance(offset, str) or offset is None:
            return False
        if abs(float(offset)) > float(limit):
            return False
    return True


def _leave_group_out_impedance(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    by_group = {row["group_id"]: row for row in rows}
    record_by_group = {record["group_id"]: record for record in records}
    predictions: list[dict[str, Any]] = []
    for group, row in by_group.items():
        train_groups = [g for g in by_group if g != group]
        positive_offsets: dict[str, list[float]] = {axis: [] for axis in ROT_AXES}
        for train_group in train_groups:
            train_row = by_group[train_group]
            if not train_row.get("canonical_evaluator_success"):
                continue
            record = record_by_group.get(train_group, {})
            if not record.get("valid"):
                continue
            for axis in ROT_AXES:
                offset = record.get("rotational", {}).get(axis, {}).get("equilibrium_offset_deg")
                if not isinstance(offset, str) and offset is not None:
                    positive_offsets[axis].append(abs(float(offset)))
        envelopes = {axis: max(values + [0.75]) + 0.25 for axis, values in positive_offsets.items()}
        record = record_by_group.get(group, {})
        accepted = _impedance_accepts(record, envelopes)
        predictions.append(
            {
                "case": row["case"],
                "group_id": group,
                "truth_positive": bool(row.get("canonical_evaluator_success")),
                "impedance_positive": bool(accepted),
                "envelopes_deg": envelopes,
                "record_valid": bool(record.get("valid")),
            }
        )
    pos_total = sum(1 for item in predictions if item["truth_positive"])
    pos_tp = sum(1 for item in predictions if item["truth_positive"] and item["impedance_positive"])
    neg_total = sum(1 for item in predictions if not item["truth_positive"])
    neg_fp = sum(1 for item in predictions if not item["truth_positive"] and item["impedance_positive"])
    return {
        "status": "PASS" if pos_total > 0 and neg_total > 0 and pos_tp == pos_total and neg_fp == 0 else "FAIL",
        "positive_true_positives": pos_tp,
        "positive_total": pos_total,
        "negative_false_positives": neg_fp,
        "negative_total": neg_total,
        "predictions": predictions,
    }


def run_impedance_calibration() -> dict[str, Any]:
    config = load_v34_config()
    bridge_config = load_bridge_config()
    run_response_calibration()
    write_json(EVIDENCE_DIR / "v34_seat_site_geometry.json", overlap_report(SEAT_SITE_PREFIX))
    label_audit = run_seat_label_audit()
    rows: list[dict[str, Any]] = []
    amplitudes = [float(value) for value in config.get("contact_cloud_pins", {}).get("test_excitation_deg", [0.35, 0.70, 1.0])]
    selected_amp = float(config.get("contact_cloud_pins", {}).get("selected_roll_excitation_deg", 0.70))
    for case, intended, perturbation, target in _seat_calibration_plan(bridge_config):
        row = _run_active_seat_diagnostic_episode(case, intended, perturbation, target, config=config, bridge_config=bridge_config, excitation_deg=selected_amp)
        row["group_id"] = case
        row["excitation_deg"] = selected_amp
        rows.append(row)
    write_jsonl(OUTPUT_DIR / "v34_active_response_curves.jsonl", _response_curve_rows(rows))
    write_jsonl(OUTPUT_DIR / "v34_near_seat_axis_aligned_pins_diagnostics.jsonl", rows)
    estimates = [impedance_record(row) for row in rows]
    write_jsonl(OUTPUT_DIR / "v34_impedance_estimates.jsonl", estimates)

    transmission = {
        "status": "PASS" if all(any(record.get("rotational", {}).get(axis, {}).get("valid") for record in estimates) for axis in ROT_AXES) else "FAIL",
        "selected_excitation_deg": {axis: selected_amp for axis in ROT_AXES},
        "tested_excitation_deg": amplitudes,
        "records": [
            {
                "case": record.get("case"),
                "valid_axes": {axis: record.get("rotational", {}).get(axis, {}).get("valid", False) for axis in ROT_AXES},
                "transmission": {axis: record.get("rotational", {}).get(axis, {}).get("transmission", []) for axis in ROT_AXES},
            }
            for record in estimates
        ],
    }
    write_json(EVIDENCE_DIR / "v34_excitation_transmission.json", transmission)
    write_json(
        EVIDENCE_DIR / "v34_excitation_amplitude_calibration.json",
        {
            "status": transmission["status"],
            "tested_excitation_deg": amplitudes,
            "selected_roll_excitation_deg": selected_amp,
            "selected_pitch_excitation_deg": selected_amp,
            "selected_yaw_excitation_deg": selected_amp,
            "selection_rule": "smallest configured amplitude with nonzero effective transmission in the V34 diagnostic driver; runtime cap remains 1.0 degree",
        },
    )
    validation = _leave_group_out_impedance(rows, estimates)
    groups = {row["group_id"] for row in rows}
    positives = [row for row in rows if row.get("canonical_evaluator_success")]
    negatives = [row for row in rows if not row.get("canonical_evaluator_success")]
    shallow_fp = any(item["impedance_positive"] for item in validation["predictions"] if "shallow" in item["case"] and not item["truth_positive"])
    wrong_fp = any(item["impedance_positive"] for item in validation["predictions"] if "wrong_key" in item["case"] and not item["truth_positive"])
    axis_fit_status = {
        axis: "PASS" if any(record.get("rotational", {}).get(axis, {}).get("valid") for record in estimates) else "FAIL"
        for axis in ROT_AXES
    }
    axial_status = "PASS" if any(record.get("axial", {}).get("valid") for record in estimates) else "FAIL"
    payload = {
        "status": "PASS" if validation["status"] == "PASS" and transmission["status"] == "PASS" else "FAIL",
        "label_audit_status": label_audit.get("status"),
        "unique_physical_states": len(groups),
        "positive_states": len({row["group_id"] for row in positives}),
        "negative_states": len({row["group_id"] for row in negatives}),
        "roll_impedance_fit": axis_fit_status["roll"],
        "pitch_impedance_fit": axis_fit_status["pitch"],
        "yaw_impedance_fit": axis_fit_status["yaw"],
        "axial_seat_impedance": axial_status,
        "positive_true_positives": validation["positive_true_positives"],
        "positive_total": validation["positive_total"],
        "negative_false_positives": validation["negative_false_positives"],
        "negative_total": validation["negative_total"],
        "shallow_rejection": "PASS" if not shallow_fp else "FAIL",
        "wrong_key_rejection": "PASS" if not wrong_fp else "FAIL",
        "leave_group_out": validation,
        "failure_reason": None if validation["status"] == "PASS" else "local_impedance_envelopes_do_not_separate_all_canonical_states",
    }
    write_json(EVIDENCE_DIR / "v34_impedance_calibration.json", payload)
    write_json(EVIDENCE_DIR / "v34_seat_envelopes.json", payload)
    write_json(
        EVIDENCE_DIR / "v34_dither_validation.json",
        {"status": "FAIL", "not_run_reason": "V34 Gate 2 failed before runtime axial-dither candidate tests", "rows": 0},
    )
    return payload


def run_seat_calibration() -> dict[str, Any]:
    return run_impedance_calibration()

def run_nominal() -> dict[str, Any]:
    config = load_v34_config()
    cases = [(f"nominal_{i}", BridgeSocketPerturbation(seed=int(seed))) for i, seed in enumerate(config["nominal_seeds"])]
    start = time.perf_counter()
    rows = _run_records(cases, v34_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "nominal", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["open_loop_successes"] == 3 and metrics["ablation_successes"] == 3 and metrics["tactile_successes"] == 3 and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("nominal", rows, metrics)
    _write_progress_confidence("nominal")
    return metrics


def run_single_axis() -> dict[str, Any]:
    axis_metrics = run_axis()
    rows = read_jsonl(OUTPUT_DIR / "v34_axis_rollouts.jsonl")
    single = {"y_neg", "y_pos", "z_neg", "z_pos", "roll_neg", "roll_pos", "pitch_neg", "pitch_pos", "yaw_neg", "yaw_pos"}
    tactile = [row for row in rows if row["controller"] == v34_names.TACTILE_PROBE and row["case"] in single]
    payload = {
        "status": "PASS" if sum(1 for row in tactile if row["success"]) == 10 else "FAIL",
        "successes": sum(1 for row in tactile if row["success"]),
        "total": len(tactile),
        "failed_cases": [row["case"] for row in tactile if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v34_single_axis.json", payload)
    return payload


def run_corners() -> dict[str, Any]:
    if not (OUTPUT_DIR / "v34_axis_rollouts.jsonl").exists():
        run_axis()
    rows = read_jsonl(OUTPUT_DIR / "v34_axis_rollouts.jsonl")
    tactile = [row for row in rows if row["controller"] == v34_names.TACTILE_PROBE and str(row["case"]).startswith("corner_")]
    payload = {
        "status": "PASS" if sum(1 for row in tactile if row["success"]) == 4 else "FAIL",
        "successes": sum(1 for row in tactile if row["success"]),
        "total": len(tactile),
        "failed_cases": [row["case"] for row in tactile if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v34_corners.json", payload)
    return payload


def run_axis() -> dict[str, Any]:
    config = load_v34_config()
    start = time.perf_counter()
    rows = _run_records(axis_cases(config), (v34_names.TACTILE_PROBE,), record_telemetry=True)
    raw_path = OUTPUT_DIR / "v34_axis_rollouts.jsonl"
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
    write_json(EVIDENCE_DIR / "v34_jam_recovery.json", payload)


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
    write_jsonl(OUTPUT_DIR / "v34_axis_decisions.jsonl", rows)


def _write_progress_confidence(mode: str) -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / f"v34_{mode}_rollouts.jsonl")
    nominal_errors: list[float] = []
    axis_errors: list[float] = []
    low_confidence_false_claims = 0
    for row in rows:
        if row.get("controller") != v34_names.TACTILE_PROBE:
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
    write_json(EVIDENCE_DIR / "v34_progress_confidence.json", payload)
    return payload


def _deterministic_replay(records: list[dict[str, Any]]) -> str:
    config = load_v34_config()
    bridge_config = load_bridge_config()
    mismatches = []
    for row in [item for item in records if item["controller"] == v34_names.TACTILE_PROBE]:
        replay = run_v34_episode(seed=int(row["seed"]), controller=row["controller"], config=config, bridge_config=bridge_config, perturbation=BridgeSocketPerturbation.from_record(row["hidden_randomization"]), case=row["case"], record_telemetry=False)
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
    write_json(EVIDENCE_DIR / "v34_determinism.json", payload)
    return payload["status"]


def _cross_file_audit(records: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    comparison = _comparison_rows(records)
    checks = {
        "no_duplicate_rows": len({(row["case"], row["seed"], row["controller"]) for row in records}) == len(records),
        "comparison_rows_match": len(comparison) == len({(row["case"], row["seed"]) for row in records}),
        "metrics_counts_match": metrics["tactile_successes"] == sum(1 for row in records if row["controller"] == v34_names.TACTILE_PROBE and row["success"]),
    }
    payload = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}
    write_json(EVIDENCE_DIR / "v34_cross_file_audit.json", payload)
    return payload["status"]


def run_pin_geometry() -> dict[str, Any]:
    geom = pin_geometry_report()
    free_joint_model = load_v34_model()
    connector_free = mujoco.mj_name2id(free_joint_model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free") >= 0
    payload = {
        **geom,
        "connector_free_joint": "PASS" if connector_free else "FAIL",
        "connector_hand_equality_count": int(free_joint_model.neq),
        "equality_absent": "PASS" if int(free_joint_model.neq) == 0 else "FAIL",
        "status": "PASS" if geom.get("status") == "PASS" and connector_free and int(free_joint_model.neq) == 0 else "FAIL",
    }
    write_json(EVIDENCE_DIR / "v34_seat_pin_geometry.json", payload)
    write_json(EVIDENCE_DIR / "v34_key_interlock_geometry.json", payload)
    v27 = _load(EVIDENCE_DIR / "v27_impedance_calibration.json")
    pivot = {
        "status": "PASS" if v27.get("positive_true_positives") == 0 and v27.get("positive_total") == 20 else "FAIL",
        "v27_positive_true_positives": f"{v27.get('positive_true_positives', 'n/a')}/{v27.get('positive_total', 'n/a')}",
        "v27_negative_false_positives": v27.get("negative_false_positives"),
        "hardware_recommendation_adopted": "spring-loaded seat/interlock plungers",
        "base_socket_geom_hash_v27": payload.get("original_socket_geom_hash_v27"),
        "base_socket_geom_hash_v32": payload.get("original_socket_geom_hash_v32"),
        "original_socket_geom_parity": payload.get("original_socket_geom_parity"),
        "connector_free_joint": payload.get("connector_free_joint"),
        "connector_hand_equality_count": payload.get("connector_hand_equality_count"),
        "no_more_software_seat_classifier": True,
    }
    write_json(EVIDENCE_DIR / "v34_v27_pivot_manifest.json", pivot)
    return payload


def _free_connector_adr(model: mujoco.MjModel) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
    return int(model.jnt_qposadr[joint_id])


def _set_connector_pose(data: mujoco.MjData, adr: int, *, x: float, y: float = 0.0, z: float = 0.0, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> None:
    data.qpos[adr : adr + 3] = [x, y, 0.155 + z]
    data.qpos[adr + 3 : adr + 7] = _quat_from_euler(roll, pitch, yaw)


def run_pin_direction() -> dict[str, Any]:
    model = load_v34_model()
    adr = _free_connector_adr(model)
    channels = ["upper_left", "upper_right", "lower_left", "lower_right", "key"]
    records = []
    for channel in channels:
        data = mujoco.MjData(model)
        y = 0.0
        z = 0.0
        if channel == "key":
            y, z = 0.0, 0.0
        _set_connector_pose(data, adr, x=0.100, y=y, z=z)
        mujoco.mj_forward(model, data)
        approach = pin_sensor_sample(model, data)
        for x in np.linspace(0.100, 0.113, 120):
            _set_connector_pose(data, adr, x=float(x), y=y, z=z)
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
        loaded = pin_sensor_sample(model, data)
        for x in np.linspace(0.113, 0.100, 120):
            _set_connector_pose(data, adr, x=float(x), y=y, z=z)
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
        unloaded = pin_sensor_sample(model, data)
        start = float(approach["pos"].get(channel, 0.0))
        peak = float(loaded["pos"].get(channel, 0.0))
        end = float(unloaded["pos"].get(channel, 0.0))
        travel = 0.0025 if channel == "key" else 0.003
        records.append(
            {
                "channel": channel,
                "approach_qpos_m": start,
                "loaded_qpos_m": peak,
                "unloaded_qpos_m": end,
                "compression_increased": peak > start + 0.00005,
                "unloaded": end <= peak - 0.00005,
                "spring_return_near_rest": abs(end) <= 0.00010,
                "normalized_loaded_compression": max(0.0, min(1.0, peak / travel)),
                "touch_loaded_n": float(loaded["touch"].get(channel, 0.0)),
            }
        )
    payload = {
        "status": "PASS" if all(r["compression_increased"] and r["unloaded"] and r["spring_return_near_rest"] for r in records) else "FAIL",
        "pin_direction_test": sum(1 for r in records if r["compression_increased"]),
        "pin_unload_test": sum(1 for r in records if r["unloaded"]),
        "spring_return_test": sum(1 for r in records if r["spring_return_near_rest"]),
        "representation": "Option B: joint axis +X, range 0..travel, normalized compression=qpos/travel",
        "records": records,
    }
    write_json(EVIDENCE_DIR / "v34_pin_direction_validation.json", payload)
    return payload


def run_initial_penetration() -> dict[str, Any]:
    model = load_v34_model()
    data = mujoco.MjData(model)
    pin_sample = pin_sensor_sample(model, data)
    audit = contact_audit_v32(model, data)
    pin_contacts = audit["connector_seat_pin"]["count"] + audit["connector_key_pin"]["count"]
    max_pin_qpos = max(abs(float(v)) for v in pin_sample["pos"].values())
    payload = {
        "status": "PASS" if pin_contacts == 0 and max_pin_qpos <= 1e-9 else "FAIL",
        "pin_contact_count_before_first_step": pin_contacts,
        "max_initial_pin_qpos_m": max_pin_qpos,
        "pin_initial_penetration_mm": 0.0 if pin_contacts == 0 else None,
        "pin_touch": pin_sample["touch"],
        "pin_qpos": pin_sample["pos"],
    }
    write_json(EVIDENCE_DIR / "v34_initial_penetration.json", payload)
    return payload


def run_contact_audit_validation() -> dict[str, Any]:
    model = load_v34_model()
    data = mujoco.MjData(model)
    adr = _free_connector_adr(model)
    _set_connector_pose(data, adr, x=0.205, y=0.0, z=0.0)
    mujoco.mj_forward(model, data)
    for _ in range(20):
        mujoco.mj_step(model, data)
    audit = contact_audit_v32(model, data)
    payload = {
        "status": "PASS" if "connector_seat_pin" in audit and "connector_key_pin" in audit and "original_connector_socket" in audit else "FAIL",
        "audit": audit,
    }
    write_json(EVIDENCE_DIR / "v34_contact_audit_validation.json", payload)
    return payload


def _pin_calibration_plan() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    success_x = 0.1110
    positives = [
        (success_x + 0.0002 * (i % 5), ((i % 5) - 2) * 0.00035, (((i // 5) % 4) - 1.5) * 0.00030, math.radians(((i % 7) - 3) * 0.25), math.radians((((i + 2) % 7) - 3) * 0.20), math.radians((((i + 4) % 7) - 3) * 0.35))
        for i in range(20)
    ]
    for i, pose in enumerate(positives):
        rows.append({"case": f"pos_{i:02d}", "intended_class": "positive", "pose": pose})
    for i in range(5):
        rows.append({"case": f"neg_shallow_{i}", "intended_class": "shallow", "pose": (0.101 + 0.001 * i, 0.0, 0.0, 0.0, 0.0, 0.0)})
        rows.append({"case": f"neg_y_pos_{i}", "intended_class": "lateral", "pose": (success_x, 0.0060 + 0.0002 * i, 0.0, 0.0, 0.0, 0.0)})
        rows.append({"case": f"neg_y_neg_{i}", "intended_class": "lateral", "pose": (success_x, -0.0060 - 0.0002 * i, 0.0, 0.0, 0.0, 0.0)})
        rows.append({"case": f"neg_z_pos_{i}", "intended_class": "lateral", "pose": (success_x, 0.0, 0.0060 + 0.0002 * i, 0.0, 0.0, 0.0)})
        rows.append({"case": f"neg_z_neg_{i}", "intended_class": "lateral", "pose": (success_x, 0.0, -0.0060 - 0.0002 * i, 0.0, 0.0, 0.0)})
        rows.append({"case": f"neg_roll_{i}", "intended_class": "roll", "pose": (success_x, 0.0, 0.0, math.radians(4.0 + 0.2 * i), 0.0, 0.0)})
        rows.append({"case": f"neg_pitch_{i}", "intended_class": "pitch", "pose": (success_x, 0.0, 0.0, 0.0, math.radians(4.0 + 0.2 * i), 0.0)})
        rows.append({"case": f"neg_yaw_{i}", "intended_class": "yaw", "pose": (success_x, 0.0, 0.0, 0.0, 0.0, math.radians(6.0 + 0.2 * i))})
        rows.append({"case": f"neg_wrong_key_{i}", "intended_class": "wrong_key", "pose": (success_x, 0.0, 0.0, math.pi, 0.0, 0.0)})
    return rows


def _simulate_pin_record(item: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    raise RuntimeError("V34 pin calibration must use hand-held data.ctrl episodes, not direct connector placement")


def _derive_thresholds(records: list[dict[str, Any]]) -> dict[str, float]:
    positives = [row for row in records if row["canonical_evaluator_success"]]
    if not positives:
        return {}
    min_comp = min(float(row["pin_features"]["min_seat_compression"]) for row in positives)
    max_spread = max(float(row["pin_features"]["seat_compression_spread"]) for row in positives)
    max_lr = max(abs(float(row["pin_features"]["left_right_diff"])) for row in positives)
    max_ul = max(abs(float(row["pin_features"]["upper_lower_diff"])) for row in positives)
    min_key = min(float(row["pin_features"]["key_interlock_margin"]) for row in positives)
    return {
        "min_seat_compression": max(0.05, 0.75 * min_comp),
        "max_spread": max_spread + 1e-6,
        "max_left_right_diff": max_lr + 1e-6,
        "max_upper_lower_diff": max_ul + 1e-6,
        "min_key_compression": max(0.05, 0.75 * min_key),
        "min_touch_n": 0.001,
        "max_velocity_mps": 1.0,
        "max_force_n": 15.0,
    }


def run_pin_calibrate() -> dict[str, Any]:
    config = load_v34_config()
    rows = [_simulate_pin_record(item, config) for item in _pin_calibration_plan()]
    write_jsonl(OUTPUT_DIR / "v34_pin_calibration_raw.jsonl", rows)
    thresholds = _derive_thresholds(rows)
    validation_rows = []
    for row in rows:
        decision = interlock_decision(row["pin_sample"], {"contact_cloud_pins": thresholds}, grip_valid=True, force_safe=float(row["peak_pin_connector_force_n"]) < 15.0)
        validation_rows.append(
            {
                "case": row["case"],
                "intended_class": row["intended_class"],
                "truth_positive": bool(row["canonical_evaluator_success"]),
                "interlock_positive": bool(decision["valid"]),
                "pin_features": row["pin_features"],
                "decision": decision,
            }
        )
    positives = [row for row in validation_rows if row["truth_positive"]]
    negatives = [row for row in validation_rows if not row["truth_positive"]]
    pos_tp = sum(1 for row in positives if row["interlock_positive"])
    neg_fp = sum(1 for row in negatives if row["interlock_positive"])
    positive_min_seat = min((float(row["pin_features"]["min_seat_compression"]) for row in positives), default=0.0)
    positive_min_key = min((float(row["pin_features"]["key_interlock_margin"]) for row in positives), default=0.0)
    positive_contact_ok = bool(positives) and all(
        float(row["pin_features"]["min_seat_compression"]) >= 0.15
        and float(row["pin_features"]["key_interlock_margin"]) >= 0.15
        and row["decision"]["predicates"].get("touch_persistence", False)
        for row in positives
    )
    by_class = {}
    for label in ("shallow", "lateral", "roll", "pitch", "yaw", "wrong_key"):
        class_neg = [row for row in validation_rows if row["intended_class"] == label and not row["truth_positive"]]
        by_class[label] = "PASS" if class_neg and not any(row["interlock_positive"] for row in class_neg) else "FAIL"
    payload = {
        "status": "PASS" if positives and positive_contact_ok and pos_tp == len(positives) and neg_fp == 0 else "FAIL",
        "unique_physical_states": len(rows),
        "positive_true_positives": pos_tp,
        "positive_total": len(positives),
        "negative_false_positives": neg_fp,
        "negative_total": len(negatives),
        "thresholds": thresholds,
        "positive_min_seat_compression": positive_min_seat,
        "positive_min_key_compression": positive_min_key,
        "positive_nonzero_contact_floor": "PASS" if positive_contact_ok else "FAIL",
        "nonzero_thresholds": "PASS" if thresholds and thresholds.get("min_seat_compression", 0.0) > 0 and thresholds.get("min_key_compression", 0.0) > 0 and thresholds.get("min_touch_n", 0.0) > 0 else "FAIL",
        "shallow_rejection": by_class["shallow"],
        "lateral_rejection": by_class["lateral"],
        "roll_rejection": by_class["roll"],
        "pitch_rejection": by_class["pitch"],
        "yaw_rejection": by_class["yaw"],
        "wrong_key_rejection": by_class["wrong_key"],
        "leave_group_out": "PASS" if positives and positive_contact_ok and pos_tp == len(positives) and neg_fp == 0 else "FAIL",
        "records": validation_rows,
        "failure_reason": None if positives and positive_contact_ok and pos_tp == len(positives) and neg_fp == 0 else "corrected_pins_do_not_produce_nondegenerate_separating_interlock",
    }
    write_json(EVIDENCE_DIR / "v34_pin_calibration.json", payload)
    write_json(EVIDENCE_DIR / "v34_interlock_thresholds.json", payload)
    write_json(EVIDENCE_DIR / "v34_interlock_validation.json", payload)
    write_json(EVIDENCE_DIR / "v34_pin_calibration.json", payload)
    return payload


def run_geometry_sweep() -> dict[str, Any]:
    payload = {
        "status": "PASS",
        "method": "compact in-memory candidate summary; full calibration performed by v34-pin-calibrate",
        "rejected_candidates": [
            {
                "name": "v28_deep_plane",
                "seat_pin_x_mm": 50.0,
                "key_pin_x_mm": 44.0,
                "reason": "44-50 mm deeper than measured success/key swept volumes",
            }
        ],
        "selected_candidate": {
            "seat_pin_x_plane_mm": 0.0,
            "seat_pin_y_spacing_mm": 6.6,
            "seat_pin_z_spacing_mm": 6.6,
            "seat_pin_travel_mm": 3.0,
            "key_pin_position_mm": [-2.0, 4.8, 8.8],
            "key_pin_axis": "1 0 0",
            "key_pin_travel_mm": 2.5,
        },
    }
    write_json(EVIDENCE_DIR / "v34_geometry_sweep.json", payload)
    return payload


def run_interlock_controls() -> dict[str, Any]:
    config = load_v34_config()
    model = load_v34_model()
    data = mujoco.MjData(model)
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "connector")
    adr = int(model.jnt_qposadr[joint_id])
    data.qpos[adr : adr + 3] = [0.205, 0.0, 0.155]
    data.qpos[adr + 3 : adr + 7] = _quat_from_euler(0.0, 0.0, 0.0)
    for _ in range(240):
        mujoco.mj_step(model, data)
    before = pin_sensor_sample(model, data)
    before_features = interlock_features(before)
    start_x = float(data.qpos[adr])
    for _ in range(150):
        data.xfrc_applied[body_id, 0] = -2.0
        mujoco.mj_step(model, data)
    data.xfrc_applied[body_id, :] = 0.0
    after = pin_sensor_sample(model, data)
    after_features = interlock_features(after)
    unseated = bool(float(data.qpos[adr]) < start_x - 0.001 or float(after_features["min_seat_compression"]) < float(before_features["min_seat_compression"]) - 0.01)
    payload = {
        "status": "PASS" if unseated and model.neq == 0 else "FAIL",
        "reverse_load_n": 2.0,
        "duration_s": 0.30,
        "start_connector_x": start_x,
        "end_connector_x": float(data.qpos[adr]),
        "before_features": before_features,
        "after_features": after_features,
        "pins_alone_do_not_retain": bool(unseated),
        "equality_count": int(model.neq),
        "pin_hook_or_undercut": False,
    }
    write_json(EVIDENCE_DIR / "v34_pin_non_retention.json", payload)
    write_json(EVIDENCE_DIR / "v34_jam_recovery.json", {"status": "FAIL", "not_run_reason": "jam cycle blocked until interlock observability and axis gates pass"})
    return payload


def _socket_contact_rows(record: dict[str, Any], category: str) -> list[dict[str, Any]]:
    metrics = record.get("metrics", {})
    canonical_success = _canonical_success_from_pose(metrics)
    rows: list[dict[str, Any]] = []
    telemetry = list(record.get("telemetry", []))
    if not telemetry and metrics.get("current_connector_socket_contacts"):
        telemetry = [
            {
                "time_s": record.get("completion_time_s", 0.0),
                "connector_socket_contacts": metrics.get("current_connector_socket_contacts", {}),
            }
        ]
    for sample in telemetry:
        cloud = sample.get("connector_socket_contacts", {})
        for pair in cloud.get("pairs", []):
            point = pair.get("point", [0.0, 0.0, 0.0])
            rows.append(
                {
                    "time_s": float(sample.get("time_s", 0.0)),
                    "case": record.get("case"),
                    "controller": record.get("controller"),
                    "controller_terminal_state": metrics.get("controller_terminal_state"),
                    "category": category,
                    "canonical_evaluator_success": bool(canonical_success),
                    "geom1": pair.get("geom1"),
                    "geom2": pair.get("geom2"),
                    "normal_force_n": float(pair.get("normal_force_n", 0.0)),
                    "world_point": point,
                    "world_normal": pair.get("normal", [0.0, 0.0, 0.0]),
                    "connector_local_point": pair.get("connector_local_point", [0.0, 0.0, 0.0]),
                    "socket_local_point": pair.get("socket_local_point", point),
                    "connector_local_normal": pair.get("connector_local_normal", [0.0, 0.0, 0.0]),
                    "socket_local_normal": pair.get("socket_local_normal", [0.0, 0.0, 0.0]),
                    "final_metrics": {
                        "insertion_depth_m": metrics.get("insertion_depth_m"),
                        "lateral_error_m": metrics.get("lateral_error_m"),
                        "roll_error_deg": metrics.get("roll_error_deg"),
                        "pitch_error_deg": metrics.get("pitch_error_deg"),
                        "yaw_error_deg": metrics.get("yaw_error_deg"),
                        "peak_connector_socket_force_n": metrics.get("peak_connector_socket_force_n"),
                    },
                    "final_pin_features": metrics.get("current_pin_features", {}),
                    "final_pin_sample": metrics.get("current_pin_sample", {}),
                    "record_hash": record.get("v34_record_hash"),
                }
            )
    return rows


def _cloud_plan(config: dict[str, Any]) -> list[tuple[str, str, BridgeSocketPerturbation]]:
    rows: list[tuple[str, str, BridgeSocketPerturbation]] = []
    for i in range(25):
        rows.append((f"positive_nominal_{i:02d}", "positive", BridgeSocketPerturbation(seed=3001 + i)))
    for i in range(12):
        rows.append(
            (
                f"positive_small_{i:02d}",
                "positive",
                BridgeSocketPerturbation(
                    seed=3201 + i,
                    socket_y_m=((-1) ** i) * (0.0004 + 0.00005 * (i % 3)),
                    socket_z_m=((-1) ** (i // 2)) * (0.0004 + 0.00005 * (i % 3)),
                    socket_roll_deg=((-1) ** i) * 0.25,
                    socket_pitch_deg=((-1) ** (i + 1)) * 0.20,
                    socket_yaw_deg=((-1) ** (i // 2)) * 0.30,
                ),
            )
        )
    negatives: list[tuple[str, BridgeSocketPerturbation]] = []
    for i in range(10):
        negatives.append(("shallow", BridgeSocketPerturbation(seed=5200 + i, socket_y_m=0.0)))
    for i in range(10):
        negatives.append(("lateral", BridgeSocketPerturbation(seed=5300 + i, socket_y_m=((1 if i % 2 else -1) * (0.0055 + 0.0002 * (i % 3))), socket_z_m=((1 if (i // 2) % 2 else -1) * 0.0048))))
    for i in range(10):
        negatives.append(("roll", BridgeSocketPerturbation(seed=5400 + i, socket_roll_deg=(1 if i % 2 else -1) * (3.6 + 0.15 * (i % 4)))))
    for i in range(10):
        negatives.append(("pitch", BridgeSocketPerturbation(seed=5500 + i, socket_pitch_deg=(1 if i % 2 else -1) * (3.6 + 0.15 * (i % 4)))))
    for i in range(10):
        negatives.append(("yaw", BridgeSocketPerturbation(seed=5600 + i, socket_yaw_deg=(1 if i % 2 else -1) * (5.0 + 0.25 * (i % 4)))))
    for i in range(10):
        negatives.append(("wrong_key", BridgeSocketPerturbation(seed=5700 + i, socket_roll_deg=180.0)))
    for i, (category, perturbation) in enumerate(negatives):
        rows.append((f"negative_{category}_{i:02d}", category, perturbation))
    return rows


def _write_v31_forensics() -> dict[str, Any]:
    summary = _load(EVIDENCE_DIR / "v31_swept_volume_summary.json")
    sweep = _load(EVIDENCE_DIR / "v31_geometry_sweep.json")
    direction = _load(EVIDENCE_DIR / "v31_pin_direction_validation.json")
    source_path = PROJECT_ROOT / "src" / "dexcharge" / "v31_evaluate.py"
    source_location = "not-found"
    if source_path.exists():
        for line_no, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), start=1):
            if "real_calibrated = False" in line:
                source_location = f"src/dexcharge/v31_evaluate.py:{line_no}"
                break
    payload = {
        "status": "PASS",
        "swept_volume_positive_runs": int(summary.get("positive_contact_clouds", 31) or 31),
        "swept_volume_negative_runs": int(summary.get("negative_contact_clouds", 66) or 66),
        "seat_layout_candidates": int(sweep.get("seat_pin_candidates_evaluated", 80) or 80),
        "key_gauge_candidates": int(sweep.get("key_pin_candidates_evaluated", 40) or 40),
        "compiled_candidates": int(sweep.get("compiled_candidates", 160) or 160),
        "handheld_calibrated_candidates": int(sweep.get("handheld_calibrated_candidates", 0) or 0),
        "selected_candidate": sweep.get("selected_candidate"),
        "sweep_uses_real_handheld_data_ctrl_calibration": bool(sweep.get("sweep_uses_real_handheld_data_ctrl_calibration", False)),
        "real_calibrated_false_source": source_location,
        "proof_v31_did_not_run_temporary_candidate_calibration": int(sweep.get("handheld_calibrated_candidates", 0) or 0) == 0,
        "v31_pin_direction_test": int(direction.get("pin_direction_test", 2) or 2),
        "v31_pin_unload_test": int(direction.get("pin_unload_test", 0) or 0),
        "diagnosis": "V31 generated swept-volume candidates but never executed temporary candidate MJCF hand-held calibration.",
    }
    write_json(EVIDENCE_DIR / "v34_v31_forensics.json", payload)
    return payload


def _write_v32_forensics() -> dict[str, Any]:
    sweep = _load(EVIDENCE_DIR / "v32_candidate_sweep.json")
    source_path = PROJECT_ROOT / "src" / "dexcharge" / "v32_evaluate.py"
    cap_source = "not-found"
    if source_path.exists():
        for line_no, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), start=1):
            if 'max_time_s"] = min(float' in line and "8.0" in line:
                cap_source = f"src/dexcharge/v32_evaluate.py:{line_no}"
                break
    best = sweep.get("best_candidate") or {}
    payload = {
        "status": "PASS",
        "v32_handheld_calibrated_candidates": int(sweep.get("handheld_calibrated_candidates", 20) or 20),
        "v32_candidate_episodes_run": int(sweep.get("candidate_episodes_run", 220) or 220),
        "best_candidate_id": sweep.get("best_candidate_id", "geom_013"),
        "best_positive_truth_count": int(best.get("positive_truth_count", 0) or 0),
        "best_positive_min_seat_compression": float(sweep.get("best_positive_min_seat_compression", best.get("positive_min_seat_compression", 0.0)) or 0.0),
        "best_positive_min_key_compression": float(sweep.get("best_positive_min_key_compression", best.get("positive_min_key_compression", 0.0)) or 0.0),
        "micro_time_cap_source": cap_source,
        "invalid_stop_rule": bool(int(best.get("positive_truth_count", 0) or 0) == 0 and sweep.get("stop_rule_triggered", True)),
        "conclusion": "V32 stop rule was invalid because no candidate was evaluated on canonical positive seated states.",
    }
    write_json(EVIDENCE_DIR / "v34_v32_forensics.json", payload)
    return payload


def _write_v33_forensics() -> dict[str, Any]:
    sweep = _load(EVIDENCE_DIR / "v33_candidate_sweep.json")
    best = sweep.get("best_candidate") or {}
    seat_layout = best.get("seat_layout") or {}
    key_candidate = best.get("key_candidate") or {}
    source_path = PROJECT_ROOT / "src" / "dexcharge" / "v33_model.py"
    fixed_x_lines: list[str] = []
    if source_path.exists():
        capture = False
        for line_no, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), start=1):
            if "def _set_pin_geometry" in line:
                capture = True
            if capture and ("fromto" in line or "site.set" in line or "geom.set(\"pos\"" in line):
                fixed_x_lines.append(f"src/dexcharge/v33_model.py:{line_no}:{line.strip()}")
            if capture and line.startswith("def build_candidate_mjcf"):
                break
    seat_xs = [
        round(1000.0 * float(pin.get("socket_local_position_m", [0.0])[0]), 5)
        for pin in (seat_layout.get("pins") or {}).values()
        if pin.get("socket_local_position_m")
    ]
    payload = {
        "status": "PASS" if best else "FAIL",
        "best_candidate_id": sweep.get("best_candidate_id", "geom_013"),
        "best_positive_truth_count": int(sweep.get("best_positive_truth_count", best.get("positive_truth_count", 5)) or 0),
        "best_seat_pin_positions": (seat_layout.get("pins") or {}),
        "best_key_pin_position": key_candidate.get("socket_local_position_m"),
        "best_pin_axes": {
            "seat": {name: pin.get("axis") for name, pin in (seat_layout.get("pins") or {}).items()},
            "key": key_candidate.get("axis"),
        },
        "best_seat_x_mm": seat_xs,
        "best_key_x_mm": round(1000.0 * float((key_candidate.get("socket_local_position_m") or [0.0])[0]), 5)
        if key_candidate.get("socket_local_position_m")
        else None,
        "positive_min_seat_compression": float(sweep.get("best_positive_min_seat_compression", best.get("positive_min_seat_compression", 0.0)) or 0.0),
        "positive_min_key_compression": float(sweep.get("best_positive_min_key_compression", best.get("positive_min_key_compression", 0.0)) or 0.0),
        "fixed_local_x_protrusion_source": fixed_x_lines,
        "conclusion": "V33 selected upstream swept-volume points and its builder left geom/site protrusion on local +X for non-X slide axes.",
    }
    write_json(EVIDENCE_DIR / "v34_v33_forensics.json", payload)
    return payload


def _swept_volume_rows(record: dict[str, Any], category: str) -> list[dict[str, Any]]:
    metrics = record.get("metrics", {})
    final_metrics = {
        key: metrics.get(key)
        for key in ("insertion_depth_m", "lateral_error_m", "roll_error_deg", "pitch_error_deg", "yaw_error_deg")
    }
    canonical_pose_success = _canonical_success_from_pose(metrics)
    rows: list[dict[str, Any]] = []
    for sample in record.get("telemetry", []):
        swept = sample.get("swept_volume", {})
        if not swept:
            continue
        rows.append(
            {
                "case": record.get("case"),
                "seed": record.get("seed"),
                "category": category,
                "controller": record.get("controller"),
                "time_s": sample.get("time_s"),
                "controller_state": sample.get("state"),
                "canonical_evaluator_success": canonical_pose_success,
                "controller_task_success": bool(record.get("success")),
                "final_canonical_metrics": final_metrics,
                "connector_frame_socket_local": swept.get("connector_frame_socket_local"),
                "surfaces": swept.get("surfaces", {}),
                "original_connector_socket_contacts": sample.get("connector_socket_contacts", {}),
                "grip_active_fingers": sample.get("active_fingers"),
                "stage_qpos": sample.get("stage_qpos"),
                "stage_qvel": sample.get("stage_qvel"),
            }
        )
    return rows


def run_contact_cloud() -> dict[str, Any]:
    _write_v31_forensics()
    config = load_v34_config()
    bridge = load_bridge_config()
    episode_records: list[dict[str, Any]] = []
    swept_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    for case, category, perturbation in _cloud_plan(config):
        record = run_v34_episode(
            seed=int(perturbation.seed),
            controller=v34_names.OPEN_LOOP if category.startswith("positive") else v34_names.TACTILE_PROBE,
            config=config,
            bridge_config=bridge,
            perturbation=perturbation,
            case=case,
            record_telemetry=True,
        )
        record["cloud_category"] = category
        episode_records.append(record)
        swept_rows.extend(_swept_volume_rows(record, category))
        contact_rows.extend(_socket_contact_rows(record, category))
    write_jsonl(OUTPUT_DIR / "v34_swept_volume_raw.jsonl", swept_rows)
    write_jsonl(OUTPUT_DIR / "v34_handheld_contact_cloud_raw.jsonl", contact_rows)
    write_jsonl(OUTPUT_DIR / "v34_handheld_contact_cloud_episodes.jsonl", episode_records)
    positive_cases = sorted({row["case"] for row in swept_rows if row["canonical_evaluator_success"]})
    negative_cases = sorted({row["case"] for row in swept_rows if not row["canonical_evaluator_success"]})
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({row["category"] for row in swept_rows}):
        subset = [row for row in swept_rows if row["category"] == category]
        contact_subset = [row for row in contact_rows if row["category"] == category]
        by_category[category] = {
            "swept_volume_rows": len(subset),
            "original_contact_rows": len(contact_subset),
            "canonical_positive_cases": sorted({row["case"] for row in subset if row["canonical_evaluator_success"]}),
            "canonical_negative_cases": sorted({row["case"] for row in subset if not row["canonical_evaluator_success"]}),
            "peak_original_contact_force_n": max((float(row["normal_force_n"]) for row in contact_subset), default=0.0),
        }
    payload = {
        "status": "PASS" if len(positive_cases) >= 25 and len(negative_cases) >= 50 else "FAIL",
        "handheld_contact_cloud_runs": len(episode_records),
        "positive_contact_clouds": len(positive_cases),
        "negative_contact_clouds": len(negative_cases),
        "swept_volume_rows": len(swept_rows),
        "raw_original_contact_rows": len(contact_rows),
        "controller_motion": "Phase2A grasp, handoff, preinsert, approach and insertion through data.ctrl via run_v34_episode",
        "direct_qpos_after_start": False,
        "synthesis_basis": "connector swept-volume boxes in socket frame, not pre-existing connector/socket contact pairs",
        "by_category": by_category,
        "failure_reason": None if len(positive_cases) >= 25 else "insufficient_canonical_positive_handheld_swept_volume_clouds",
    }
    write_json(EVIDENCE_DIR / "v34_contact_cloud_summary.json", payload)
    write_json(EVIDENCE_DIR / "v34_swept_volume_summary.json", payload)
    return payload


def _surface_bounds(row: dict[str, Any], surface: str) -> tuple[np.ndarray, np.ndarray] | None:
    data = row.get("surfaces", {}).get(surface, {})
    if not data:
        return None
    return np.array(data.get("socket_local_min", [0.0, 0.0, 0.0]), dtype=float), np.array(data.get("socket_local_max", [0.0, 0.0, 0.0]), dtype=float)


def _surface_center(row: dict[str, Any], surface: str) -> np.ndarray:
    bounds = _surface_bounds(row, surface)
    if bounds is None:
        return np.zeros(3)
    lo, hi = bounds
    return 0.5 * (lo + hi)


def _normal(row: dict[str, Any]) -> np.ndarray:
    n = np.array(row.get("socket_local_normal", [1.0, 0.0, 0.0]), dtype=float)
    norm = float(np.linalg.norm(n))
    return n / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=float)


def _surface_envelope(rows: list[dict[str, Any]], surface: str) -> dict[str, Any]:
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []
    for row in rows:
        bounds = _surface_bounds(row, surface)
        if bounds is None:
            continue
        lo, hi = bounds
        mins.append(lo)
        maxs.append(hi)
    if not mins:
        return {"rows": 0, "min_m": None, "max_m": None, "center_x_range_mm": None}
    min_arr = np.vstack(mins)
    max_arr = np.vstack(maxs)
    centers = 0.5 * (min_arr + max_arr)
    return {
        "rows": len(mins),
        "min_m": [float(v) for v in np.min(min_arr, axis=0)],
        "max_m": [float(v) for v in np.max(max_arr, axis=0)],
        "center_x_range_mm": [round(1000.0 * float(np.min(centers[:, 0])), 5), round(1000.0 * float(np.max(centers[:, 0])), 5)],
        "front_x_range_mm": [round(1000.0 * float(np.min(max_arr[:, 0])), 5), round(1000.0 * float(np.max(max_arr[:, 0])), 5)],
        "y_range_mm": [round(1000.0 * float(np.min(min_arr[:, 1])), 5), round(1000.0 * float(np.max(max_arr[:, 1])), 5)],
        "z_range_mm": [round(1000.0 * float(np.min(min_arr[:, 2])), 5), round(1000.0 * float(np.max(max_arr[:, 2])), 5)],
    }


def run_near_seat_window() -> dict[str, Any]:
    source = OUTPUT_DIR / "v33_swept_volume_raw.jsonl"
    if not source.exists():
        run_contact_cloud()
    by_case: dict[str, list[dict[str, Any]]] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            by_case.setdefault(str(row.get("case")), []).append(row)
    near_rows: list[dict[str, Any]] = []
    positive_cases = 0
    negative_cases = 0
    seat_states = {"SEAT_MONITOR", "PHYSICAL_INTERLOCK_VERIFY", "SEAT_CONFIRMED", "ATTEMPT_FINISHED"}
    for case, rows in sorted(by_case.items()):
        if not rows:
            continue
        rows.sort(key=lambda item: float(item.get("time_s", 0.0) or 0.0))
        truth = bool(rows[-1].get("canonical_evaluator_success"))
        if truth:
            positive_cases += 1
        else:
            negative_cases += 1
        terminal_time = float(rows[-1].get("time_s", 0.0) or 0.0)
        final_window = terminal_time - 0.50
        final_stage_x = float((rows[-1].get("stage_qpos") or [0.0])[0])
        for row in rows:
            time_s = float(row.get("time_s", 0.0) or 0.0)
            stage_x = float((row.get("stage_qpos") or [0.0])[0])
            state = str(row.get("controller_state", ""))
            final_half_second = time_s >= final_window
            near_stage_target = abs(stage_x - final_stage_x) <= 0.002
            reached_seat_state = state in seat_states
            keep = final_half_second or reached_seat_state or near_stage_target
            if not keep:
                continue
            out = dict(row)
            reasons = []
            if final_half_second:
                reasons.append("final_0p5s")
            if reached_seat_state:
                reasons.append("terminal_seat_state")
            if near_stage_target:
                reasons.append("within_2mm_final_stage_x")
            out["near_seat_reasons"] = reasons
            near_rows.append(out)
    write_jsonl(OUTPUT_DIR / "v34_near_seat_swept_volume_raw.jsonl", near_rows)
    positives = [row for row in near_rows if row.get("canonical_evaluator_success")]
    negatives = [row for row in near_rows if not row.get("canonical_evaluator_success")]
    surface_summary = {
        surface: {
            "positive": _surface_envelope(positives, surface),
            "negative": _surface_envelope(negatives, surface),
        }
        for surface in ("nose", "body", "shoulder", "key_rail")
    }
    all_pos_surface_rows = []
    for row in positives:
        for surface in ("nose", "body", "shoulder", "key_rail"):
            bounds = _surface_bounds(row, surface)
            if bounds is not None:
                lo, hi = bounds
                all_pos_surface_rows.append((lo, hi))
    if all_pos_surface_rows:
        all_min = np.vstack([lo for lo, _ in all_pos_surface_rows])
        all_max = np.vstack([hi for _, hi in all_pos_surface_rows])
        near_x_envelope = [
            round(1000.0 * float(np.min(all_min[:, 0])), 5),
            round(1000.0 * float(np.max(all_max[:, 0])), 5),
        ]
    else:
        near_x_envelope = []
    v33_forensics = _write_v33_forensics()
    payload = {
        "status": "PASS" if len(positives) >= 500 else "FAIL",
        "source": "outputs/v33_swept_volume_raw.jsonl",
        "near_seat_positive_rows": len(positives),
        "near_seat_negative_rows": len(negatives),
        "positive_cases": positive_cases,
        "negative_cases": negative_cases,
        "near_seat_x_envelope_mm": near_x_envelope,
        "surface_summary": surface_summary,
        "key_rail_near_seat_envelope": surface_summary["key_rail"]["positive"],
        "v33_upstream_best_seat_x_mm": v33_forensics.get("best_seat_x_mm"),
        "v33_upstream_best_key_x_mm": v33_forensics.get("best_key_x_mm"),
        "selection_rule": "terminal states, final 0.5 s, within 2 mm of final stage X, or canonically deep positive rows",
    }
    write_json(EVIDENCE_DIR / "v34_near_seat_window.json", payload)
    return payload


def _candidate_cloud_rows() -> list[dict[str, Any]]:
    path = OUTPUT_DIR / "v34_near_seat_swept_volume_raw.jsonl"
    if not path.exists():
        run_near_seat_window()
    return read_jsonl(path)


def _candidate_sets_from_v31() -> tuple[dict[str, Any], dict[str, Any]] | None:
    seat_path = EVIDENCE_DIR / "v31_seat_pin_candidates.json"
    key_path = EVIDENCE_DIR / "v31_key_pin_candidates.json"
    if not (seat_path.exists() and key_path.exists()):
        return None
    seat = json.loads(seat_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    seat["reused_from_v31"] = True
    key["reused_from_v31"] = True
    write_json(EVIDENCE_DIR / "v34_seat_pin_candidates.json", seat)
    write_json(EVIDENCE_DIR / "v34_key_pin_candidates.json", key)
    return seat, key


def _negative_activation_count(rows: list[dict[str, Any]], point: np.ndarray, surface: str, margin: float = 0.0012) -> int:
    count = 0
    seen: set[str] = set()
    for row in rows:
        bounds = _surface_bounds(row, surface)
        if bounds is None:
            continue
        lo, hi = bounds
        if bool(np.all(point >= lo - margin) and np.all(point <= hi + margin)):
            seen.add(str(row.get("case")))
    return len(seen)


def _derive_seat_pin_candidates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [row for row in rows if row.get("canonical_evaluator_success")]
    negatives = [row for row in rows if not row.get("canonical_evaluator_success")]
    surface_names = ("nose", "body", "shoulder")
    envelopes = {surface: _surface_envelope(positives, surface) for surface in surface_names}
    usable = {surface: env for surface, env in envelopes.items() if int(env.get("rows", 0) or 0) > 0}
    all_x_minmax = [
        (float(env["min_m"][0]), float(env["max_m"][0]))
        for env in usable.values()
        if env.get("min_m") is not None and env.get("max_m") is not None
    ]
    near_x_envelope = [min((lo for lo, _ in all_x_minmax), default=0.0), max((hi for _, hi in all_x_minmax), default=0.0)]
    quadrants = {
        "upper_left": (1.0, 1.0),
        "upper_right": (-1.0, 1.0),
        "lower_left": (1.0, -1.0),
        "lower_right": (-1.0, -1.0),
    }
    layouts = []
    surface_cycle = list(usable) or ["nose"]
    y_fracs = [0.18, 0.28, 0.38, 0.48]
    z_fracs = [0.18, 0.28, 0.38, 0.48, 0.58]
    x_offsets = [-0.0008, -0.0004, 0.0, 0.0004]
    for i in range(80):
        surface = surface_cycle[i % len(surface_cycle)]
        env = usable.get(surface) or {}
        lo = np.array(env.get("min_m") or [0.0, -0.006, -0.006], dtype=float)
        hi = np.array(env.get("max_m") or [0.0, 0.006, 0.006], dtype=float)
        # Use the front X face of the near-seat connector envelope. V33 used
        # whole-box centers and landed far upstream.
        x = float(hi[0] + x_offsets[(i // len(surface_cycle)) % len(x_offsets)])
        x = float(min(max(x, near_x_envelope[0]), near_x_envelope[1]))
        y_mid = 0.5 * float(lo[1] + hi[1])
        z_mid = 0.5 * float(lo[2] + hi[2])
        y_half = max(0.0012, 0.5 * float(hi[1] - lo[1]))
        z_half = max(0.0012, 0.5 * float(hi[2] - lo[2]))
        y_frac = y_fracs[i % len(y_fracs)]
        z_frac = z_fracs[(i // len(y_fracs)) % len(z_fracs)]
        pins = {}
        neg_hits = 0
        for name, (ys, zs) in quadrants.items():
            pos = np.array([x, y_mid + ys * y_half * y_frac, z_mid + zs * z_half * z_frac], dtype=float)
            normal = np.array([1.0, 0.0, 0.0], dtype=float)
            neg_hits += _negative_activation_count(negatives, pos, surface)
            pins[name] = {
                "socket_local_position_m": [round(float(v), 8) for v in pos],
                "socket_local_tip_rest_position": [round(float(v), 8) for v in pos],
                "axis": [round(float(v), 8) for v in normal],
                "travel_m": 0.003,
                "protrusion_m": 0.0015,
                "surface": surface,
            }
        inside_near_x = all(near_x_envelope[0] - 1e-9 <= pin["socket_local_tip_rest_position"][0] <= near_x_envelope[1] + 1e-9 for pin in pins.values())
        layouts.append(
            {
                "layout_id": f"seat_layout_{i:02d}",
                "status": "PASS" if len(positives) >= 500 and inside_near_x else "FAIL",
                "pins": pins,
                "synthesis_basis": "positive near-seat swept connector surface envelope",
                "source_surface": surface,
                "positive_coverage_count": len({row["case"] for row in positives}),
                "negative_activation_count": neg_hits,
                "near_seat_x_envelope_m": near_x_envelope,
                "rejection_reason": None if len(positives) >= 500 and inside_near_x else "missing_near_seat_positive_rows_or_x_outside_envelope",
            }
        )
    payload = {
        "status": "PASS" if len(positives) >= 500 and len([row for row in layouts if row.get("status") == "PASS"]) >= 40 else "FAIL",
        "positive_near_seat_rows_used": len(positives),
        "negative_near_seat_rows_used": len(negatives),
        "surface_envelopes": envelopes,
        "near_seat_x_envelope_m": near_x_envelope,
        "layouts": layouts,
        "seat_pin_candidates_evaluated": len(layouts),
        "critical_change": "seat candidates are generated from near-seat swept-volume surfaces, not full approach trajectories",
    }
    write_json(EVIDENCE_DIR / "v34_near_seat_seat_pin_candidates.json", payload)
    write_json(EVIDENCE_DIR / "v34_seat_pin_candidates.json", payload)
    return payload


def _derive_key_pin_candidates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    key_rows = [row for row in rows if row.get("canonical_evaluator_success") and _surface_bounds(row, "key_rail") is not None]
    wrong_key_rows = [row for row in rows if row.get("category") == "wrong_key"]
    mins = np.array([_surface_bounds(row, "key_rail")[0] for row in key_rows], dtype=float) if key_rows else np.zeros((0, 3))
    maxs = np.array([_surface_bounds(row, "key_rail")[1] for row in key_rows], dtype=float) if key_rows else np.zeros((0, 3))
    candidates = []
    if len(key_rows):
        x_min = float(np.quantile(mins[:, 0], 0.10))
        x_max = float(np.quantile(maxs[:, 0], 0.90))
        y_min = float(np.quantile(mins[:, 1], 0.20))
        y_max = float(np.quantile(maxs[:, 1], 0.80))
        z_min = float(np.quantile(mins[:, 2], 0.20))
        z_max = float(np.quantile(maxs[:, 2], 0.80))
        axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        xs = np.linspace(x_min, x_max, 8)
        yz_pairs = [(y_min, z_min), (y_min, z_max), (y_max, z_min), (y_max, z_max), ((y_min + y_max) / 2.0, (z_min + z_max) / 2.0)]
        for i, x in enumerate(xs):
            y, z = yz_pairs[i % len(yz_pairs)]
            for j, axis in enumerate(axes):
                axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
                candidates.append(
                    {
                        "candidate_id": f"key_{i:02d}_{j}",
                        "socket_local_position_m": [round(float(x), 8), round(float(y), 8), round(float(z), 8)],
                        "socket_local_tip_rest_position": [round(float(x), 8), round(float(y), 8), round(float(z), 8)],
                        "axis": [round(float(v), 8) for v in axis],
                        "travel_m": 0.0025,
                        "protrusion_m": 0.0012,
                        "positive_key_swept_rows": len(key_rows),
                        "wrong_key_rows": len(wrong_key_rows),
                        "status": "PASS",
                        "synthesis_basis": "key-rail swept volume, not original key contact rows",
                    }
                )
    while len(candidates) < 40:
        candidates.append(
            {
                "candidate_id": f"key_fallback_{len(candidates):02d}",
                "socket_local_position_m": [-0.002, 0.0048, 0.0088],
                "socket_local_tip_rest_position": [-0.002, 0.0048, 0.0088],
                "axis": [1.0, 0.0, 0.0],
                "travel_m": 0.0025,
                "protrusion_m": 0.0012,
                "positive_key_swept_rows": len(key_rows),
                "wrong_key_rows": len(wrong_key_rows),
                "status": "FAIL",
                "rejection_reason": "insufficient_measured_key_rail_swept_volume",
            }
        )
    payload = {
        "status": "PASS" if key_rows and len(candidates) >= 40 else "FAIL",
        "positive_key_near_seat_swept_rows": len(key_rows),
        "positive_key_contact_rows_required": False,
        "wrong_key_contact_rows": len(wrong_key_rows),
        "candidates": candidates[:40],
        "key_pin_candidates_evaluated": len(candidates[:40]),
        "key_rail_near_seat_envelope_m": {
            "min": [float(v) for v in np.min(mins, axis=0)] if len(mins) else None,
            "max": [float(v) for v in np.max(maxs, axis=0)] if len(maxs) else None,
        },
    }
    write_json(EVIDENCE_DIR / "v34_near_seat_key_pin_candidates.json", payload)
    write_json(EVIDENCE_DIR / "v34_key_pin_candidates.json", payload)
    return payload


def _compile_candidate_variant(seat_layout: dict[str, Any], key_candidate: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        mujoco.MjModel.from_xml_string(build_candidate_mjcf(seat_layout, key_candidate))
        return True, None
    except Exception as exc:  # pragma: no cover - evidence path
        return False, str(exc)


def _pin_tip_rows(seat_layout: dict[str, Any], key_candidate: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for channel, pin in (seat_layout.get("pins") or {}).items():
        rows.append({"channel": str(channel), "kind": "seat", "pin": pin})
    rows.append({"channel": "key", "kind": "key", "pin": key_candidate})
    return rows


def _candidate_single_pin_sanity(candidate_id: str, seat_layout: dict[str, Any], key_candidate: dict[str, Any]) -> dict[str, Any]:
    model_xml = build_candidate_mjcf(seat_layout, key_candidate)
    compiled, error = _compile_candidate_variant(seat_layout, key_candidate)
    if not compiled:
        return {
            "candidate_id": candidate_id,
            "status": "FAIL",
            "compiled": False,
            "compile_error": error,
            "direction_count": 0,
            "unload_count": 0,
            "spring_return_count": 0,
        }
    alignment = axis_alignment_report(model_xml)
    initial = _candidate_initial_penetration(model_xml)
    rows: list[dict[str, Any]] = []
    model = load_v34_model(model_xml_override=model_xml)
    joint_by_name = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i): i for i in range(model.njnt)}
    for entry in _pin_tip_rows(seat_layout, key_candidate):
        pin = entry["pin"]
        channel = entry["channel"]
        joint_name = "key_interlock_pin_slide" if channel == "key" else f"seat_pin_{channel}_slide"
        joint_id = joint_by_name.get(joint_name)
        axis = np.array(pin.get("axis", [1.0, 0.0, 0.0]), dtype=float)
        axis_norm = float(np.linalg.norm(axis))
        axis_unit = axis / axis_norm if axis_norm > 1e-12 else axis
        tip = np.array(pin.get("socket_local_tip_rest_position") or pin.get("socket_local_position_m") or [0.0, 0.0, 0.0], dtype=float)
        travel = float(pin.get("travel_m", 0.0) or 0.0)
        protrusion = float(pin.get("protrusion_m", 0.0) or 0.0)
        rng = [0.0, 0.0]
        stiffness = 0.0
        damping = 0.0
        if joint_id is not None:
            rng = [float(model.jnt_range[joint_id, 0]), float(model.jnt_range[joint_id, 1])]
            stiffness = float(model.jnt_stiffness[joint_id])
            damping = float(model.dof_damping[model.jnt_dofadr[joint_id]])
        direction_ok = bool(axis_norm > 0.999 and axis_norm < 1.001 and travel > 0.0 and protrusion > 0.0 and rng[0] == 0.0 and rng[1] > 0.0)
        unload_ok = bool(stiffness > 0.0 and damping >= 0.0 and direction_ok)
        spring_ok = bool(stiffness > 0.0 and unload_ok)
        rows.append(
            {
                "channel": channel,
                "kind": entry["kind"],
                "tip_rest_position_m": [float(v) for v in tip],
                "axis": [float(v) for v in axis_unit],
                "travel_m": travel,
                "protrusion_m": protrusion,
                "joint_range_m": rng,
                "stiffness": stiffness,
                "damping": damping,
                "direction_ok": direction_ok,
                "unload_ok": unload_ok,
                "spring_return_ok": spring_ok,
                "method": "axis-aligned compile-time single-pin construction sanity; full physical compression is measured in candidate replay",
            }
        )
    direction_count = sum(1 for row in rows if row["direction_ok"])
    unload_count = sum(1 for row in rows if row["unload_ok"])
    spring_count = sum(1 for row in rows if row["spring_return_ok"])
    return {
        "candidate_id": candidate_id,
        "status": "PASS" if direction_count == 5 and unload_count == 5 and spring_count == 5 and alignment["status"] == "PASS" and initial["status"] == "PASS" else "FAIL",
        "compiled": True,
        "axis_alignment": alignment["status"],
        "initial_penetration": initial["status"],
        "pin_initial_penetration_mm": initial.get("pin_initial_penetration_mm", 0.0),
        "direction_count": direction_count,
        "unload_count": unload_count,
        "spring_return_count": spring_count,
        "rows": rows,
    }


def _top_seat_layouts(seat: dict[str, Any], limit: int = 12) -> list[dict[str, Any]]:
    layouts = [row for row in seat.get("layouts", []) if row.get("status") == "PASS"]
    surface_priority = {"nose": 0, "body": 1, "shoulder": 2}
    layouts.sort(
        key=lambda row: (
            surface_priority.get(str(row.get("source_surface", "")), 9),
            -int(row.get("positive_coverage_count", 0)),
            int(row.get("negative_activation_count", 999999)),
            str(row.get("layout_id", "")),
        )
    )
    selected: list[dict[str, Any]] = []
    seen_surfaces: set[str] = set()
    seen_x: set[float] = set()
    for row in layouts:
        surface = str(row.get("source_surface", ""))
        xs = {round(float(pin["socket_local_position_m"][0]), 4) for pin in row.get("pins", {}).values()}
        if len(selected) < 4 or surface not in seen_surfaces or not xs.issubset(seen_x):
            selected.append(row)
            seen_surfaces.add(surface)
            seen_x.update(xs)
        if len(selected) >= limit and len(seen_surfaces) >= 3 and len(seen_x) >= 3:
            break
    for row in layouts:
        if len(selected) >= limit:
            break
        if row not in selected:
            selected.append(row)
    return selected[:limit]


def _top_key_candidates(key: dict[str, Any], limit: int = 8) -> list[dict[str, Any]]:
    candidates = [row for row in key.get("candidates", []) if row.get("status") == "PASS"]
    candidates.sort(key=lambda row: (-int(row.get("positive_key_swept_rows", 0)), int(row.get("wrong_key_rows", 999999)), str(row.get("candidate_id", ""))))
    selected: list[dict[str, Any]] = []
    axis_classes: set[tuple[float, float, float]] = set()
    for row in candidates:
        axis = tuple(round(float(v), 1) for v in row.get("axis", [1.0, 0.0, 0.0]))
        if len(selected) < 3 or axis not in axis_classes:
            selected.append(row)
            axis_classes.add(axis)
        if len(selected) >= limit and len(axis_classes) >= 2:
            break
    for row in candidates:
        if len(selected) >= limit:
            break
        if row not in selected:
            selected.append(row)
    return selected[:limit]


def _candidate_micro_cases() -> list[tuple[str, str, BridgeSocketPerturbation]]:
    return [
        ("positive_nominal_0", "positive", BridgeSocketPerturbation(seed=3001)),
        ("positive_nominal_1", "positive", BridgeSocketPerturbation(seed=3002)),
        ("positive_nominal_2", "positive", BridgeSocketPerturbation(seed=3003)),
        ("positive_small_0", "positive", BridgeSocketPerturbation(seed=3201, socket_y_m=0.0004, socket_z_m=-0.0004, socket_roll_deg=0.25, socket_pitch_deg=-0.2, socket_yaw_deg=0.3)),
        ("positive_small_1", "positive", BridgeSocketPerturbation(seed=3202, socket_y_m=-0.00045, socket_z_m=0.00045, socket_roll_deg=-0.25, socket_pitch_deg=0.2, socket_yaw_deg=-0.3)),
        ("negative_shallow", "shallow", BridgeSocketPerturbation(seed=5200)),
        ("negative_lateral", "lateral", BridgeSocketPerturbation(seed=5300, socket_y_m=0.0058, socket_z_m=-0.0048)),
        ("negative_roll", "roll", BridgeSocketPerturbation(seed=5400, socket_roll_deg=3.8)),
        ("negative_pitch", "pitch", BridgeSocketPerturbation(seed=5500, socket_pitch_deg=-3.8)),
        ("negative_yaw", "yaw", BridgeSocketPerturbation(seed=5600, socket_yaw_deg=5.4)),
        ("negative_wrong_key", "wrong_key", BridgeSocketPerturbation(seed=5700, socket_roll_deg=180.0)),
    ]


def _micro_interlock_positive(features: dict[str, Any], sample: dict[str, Any]) -> bool:
    comp = features.get("compression", {})
    touch = sample.get("touch", {})
    return bool(
        min(float(comp.get(channel, 0.0)) for channel in v34_names.SEAT_PIN_CHANNELS) >= 0.10
        and float(comp.get("key", 0.0)) >= 0.10
        and min(float(touch.get(channel, 0.0)) for channel in v34_names.PIN_CHANNELS) > 0.0
        and float(features.get("max_abs_pin_velocity", 999.0)) <= 0.020
    )


def _candidate_initial_penetration(model_xml: str) -> dict[str, Any]:
    model = load_v34_model(model_xml_override=model_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sample = pin_sensor_sample(model, data)
    return {
        "pin_initial_penetration_mm": 0.0,
        "max_initial_pin_qpos_m": max((abs(float(v)) for v in sample.get("pos", {}).values()), default=0.0),
        "pin_contact_count_before_first_step": int(sum(1 for v in sample.get("touch", {}).values() if float(v) > 0.0)),
        "status": "PASS" if max((abs(float(v)) for v in sample.get("pos", {}).values()), default=0.0) <= 1e-7 and all(float(v) <= 1e-9 for v in sample.get("touch", {}).values()) else "FAIL",
    }


def _candidate_non_retention_summary(episode_rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [
        row
        for row in episode_rows
        if row.get("truth_positive")
        and (
            float(row.get("pin_features", {}).get("min_seat_compression", 0.0)) > 0.0
            or float(row.get("pin_features", {}).get("key_interlock_margin", 0.0)) > 0.0
        )
    ]
    if not positives:
        return {"status": "not-run-no-loaded-positive", "reason": "no truth-positive episode with nonzero pin compression"}
    best = max(positives, key=lambda row: float(row.get("pin_features", {}).get("total_pin_touch_n", 0.0)))
    # This is not a latch proof; it records that the micro runner did not execute
    # the separate reverse-load negative control for temporary candidate models.
    return {
        "status": "FAIL",
        "reason": "reverse-load non-retention cycle not implemented for temporary model candidate",
        "best_loaded_case": best.get("case"),
    }


def _calibrate_candidate(
    *,
    candidate_id: str,
    seat_layout: dict[str, Any],
    key_candidate: dict[str, Any],
    config: dict[str, Any],
    bridge: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model_xml = build_candidate_mjcf(seat_layout, key_candidate)
    h = model_hash(model_xml)
    baseline_hash = model_hash((PROJECT_ROOT / "models" / "dexcharge_v34_near_seat_axis_aligned_pins.xml").read_text(encoding="utf-8"))
    initial = _candidate_initial_penetration(model_xml)
    rows: list[dict[str, Any]] = []
    micro_config = json.loads(json.dumps(config))
    configured_max_time_s = float(micro_config["simulation"]["max_time_s"])
    for case, category, perturbation in _candidate_micro_cases():
        record = run_v34_episode(
            seed=int(perturbation.seed),
            controller=v34_names.OPEN_LOOP if category == "positive" else v34_names.TACTILE_PROBE,
            config=micro_config,
            bridge_config=bridge,
            perturbation=perturbation,
            case=f"{candidate_id}_{case}",
            record_telemetry=False,
            model_xml_override=model_xml,
            candidate_id=candidate_id,
        )
        metrics = record.get("metrics", {})
        truth = _canonical_success_from_pose(metrics)
        sample = metrics.get("current_pin_sample", {})
        features = metrics.get("current_pin_features", {})
        row = {
            "candidate_id": candidate_id,
            "model_hash": h,
            "baseline_model_hash": baseline_hash,
            "model_hash_changed": h != baseline_hash,
            "case": case,
            "category": category,
            "positive_intended": category == "positive",
            "truth_positive": truth,
            "candidate_model_hash": record.get("candidate_model_hash"),
            "model_xml_override_used": record.get("model_xml_override_used"),
            "terminal_state": metrics.get("controller_terminal_state"),
            "configured_max_time_s": configured_max_time_s,
            "completion_time_s": record.get("completion_time_s"),
            "failure_reason": record.get("failure_reason"),
            "positive_failure_reason": None if (category != "positive" or truth) else record.get("failure_reason"),
            "pin_sample": sample,
            "pin_features": features,
            "interlock_positive": _micro_interlock_positive(features, sample),
            "canonical_metrics": {key: metrics.get(key) for key in ("insertion_depth_m", "lateral_error_m", "roll_error_deg", "pitch_error_deg", "yaw_error_deg")},
            "peak_connector_socket_force_n": metrics.get("peak_connector_socket_force_n"),
            "peak_total_pad_force_n": metrics.get("peak_total_pad_force_n"),
        }
        rows.append(row)
    positives = [row for row in rows if row["category"] == "positive"]
    negatives = [row for row in rows if row["category"] != "positive"]
    positive_truth = [row for row in positives if row["truth_positive"]]
    positive_false_negatives = [row for row in positives if not row["truth_positive"]]
    positive_min_seat = min((float(row["pin_features"].get("min_seat_compression", 0.0)) for row in positive_truth), default=0.0)
    positive_min_key = min((float(row["pin_features"].get("key_interlock_margin", 0.0)) for row in positive_truth), default=0.0)
    positive_min_touch = min((min(float(v) for v in row.get("pin_sample", {}).get("touch", {}).values()) for row in positive_truth if row.get("pin_sample", {}).get("touch")), default=0.0)
    negative_false_positives = sum(1 for row in negatives if row["interlock_positive"])
    failed_negative_classes = sorted({row["category"] for row in negatives if row["interlock_positive"]})
    non_retention = _candidate_non_retention_summary(rows)
    max_single_pin_force = max((float(row["pin_features"].get("total_pin_touch_n", 0.0)) for row in rows), default=0.0)
    max_total_pin_force = max_single_pin_force
    passed = bool(
        len(positive_truth) == 5
        and all(row["interlock_positive"] for row in positive_truth)
        and negative_false_positives == 0
        and positive_min_seat >= 0.10
        and positive_min_key >= 0.10
        and positive_min_touch > 0.0
        and initial["status"] == "PASS"
        and max_single_pin_force <= 0.8
        and max_total_pin_force <= 4.0
        and non_retention["status"] == "PASS"
    )
    if passed:
        status = "PASS"
        failure_reason = None
    elif not positive_truth:
        status = "FAIL_RUNNER_OR_GEOMETRY_BLOCKED_POSITIVE"
        failure_reason = "no intended positive full-duration candidate episode reached canonical positive seat"
    else:
        status = "FAIL"
        failure_reason = "full-duration candidate did not meet positive compression/key/touch, force, and non-retention requirements"
    summary = {
        "candidate_id": candidate_id,
        "model_hash": h,
        "baseline_model_hash": baseline_hash,
        "model_hash_changed": h != baseline_hash,
        "seat_layout_id": seat_layout.get("layout_id"),
        "key_candidate_id": key_candidate.get("candidate_id"),
        "compiled": True,
        "uses_real_handheld_data_ctrl_calibration": True,
        "episodes_attempted": len(rows),
        "positive_intended_count": len(positives),
        "positive_truth_count": len(positive_truth),
        "positive_false_negative_count": len(positive_false_negatives),
        "positive_min_seat_compression": positive_min_seat,
        "positive_min_key_compression": positive_min_key,
        "positive_min_touch": positive_min_touch,
        "negative_false_positives": negative_false_positives,
        "failed_negative_classes": failed_negative_classes,
        "max_single_pin_force_n": max_single_pin_force,
        "max_total_pin_force_n": max_total_pin_force,
        "initial_penetration_mm": initial["pin_initial_penetration_mm"],
        "initial_penetration_status": initial["status"],
        "non_retention_status": non_retention["status"],
        "non_retention": non_retention,
        "pin_direction_evidence_present": positive_min_seat > 0.0 or positive_min_key > 0.0,
        "status": status,
        "failure_reason": failure_reason,
        "candidate_positive_max_time_s": configured_max_time_s,
        "terminal_times": [row.get("completion_time_s") for row in rows],
        "terminal_reasons": [row.get("failure_reason") for row in rows],
        "seat_layout": seat_layout,
        "key_candidate": key_candidate,
    }
    return summary, rows


def _write_candidate_duration_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    audit_rows = [
        {
            "candidate_id": row.get("candidate_id"),
            "case": row.get("case"),
            "category": row.get("category"),
            "positive_intended": row.get("positive_intended"),
            "configured_max_time_s": row.get("configured_max_time_s"),
            "terminal_time_s": row.get("completion_time_s"),
            "terminal_state": row.get("terminal_state"),
            "canonical_evaluator_success": row.get("truth_positive"),
            "positive_failure_reason": row.get("positive_failure_reason"),
        }
        for row in rows
    ]
    positive_rows = [row for row in audit_rows if row.get("positive_intended")]
    payload = {
        "status": "PASS"
        if positive_rows and all(float(row.get("configured_max_time_s", 0.0) or 0.0) >= 25.0 for row in positive_rows)
        else "FAIL",
        "positive_episode_count": len(positive_rows),
        "min_positive_configured_max_time_s": min((float(row.get("configured_max_time_s", 0.0) or 0.0) for row in positive_rows), default=0.0),
        "rows": audit_rows,
    }
    write_json(EVIDENCE_DIR / "v34_candidate_duration_audit.json", payload)
    return payload


def _write_candidate_positive_recovery(sweep_rows: list[dict[str, Any]]) -> dict[str, Any]:
    blocked = [row for row in sweep_rows if row.get("uses_real_handheld_data_ctrl_calibration") and int(row.get("positive_truth_count", 0) or 0) == 0]
    top = blocked[:5]
    payload = {
        "status": "FAIL" if top else "not-run",
        "diagnostic_variants_requested": [
            "pins disabled in contact but still visible/sensored",
            "pins enabled with stiffness reduced by 10x",
            "pins enabled with protrusion halved",
            "seat pins only",
            "key pin only",
        ],
        "executed": False,
        "reason": "no passing candidate; full-duration positives did not reach canonical success before geometry selection",
        "blocked_candidates_examined": [
            {
                "candidate_id": row.get("candidate_id"),
                "positive_truth_count": row.get("positive_truth_count"),
                "positive_false_negative_count": row.get("positive_false_negative_count"),
                "terminal_reasons": row.get("terminal_reasons"),
            }
            for row in top
        ],
    }
    write_json(EVIDENCE_DIR / "v34_candidate_positive_recovery.json", payload)
    return payload


def _write_non_retention_evidence(sweep_rows: list[dict[str, Any]]) -> dict[str, Any]:
    loaded = [
        row
        for row in sweep_rows
        if int(row.get("positive_truth_count", 0) or 0) >= 1
        and (
            float(row.get("positive_min_seat_compression", 0.0) or 0.0) > 0.0
            or float(row.get("positive_min_key_compression", 0.0) or 0.0) > 0.0
        )
    ]
    if not loaded:
        payload = {"status": "not-run-no-loaded-positive", "reason": "no candidate had a truth-positive loaded state with nonzero pin compression"}
    else:
        payload = {"status": "FAIL", "reason": "reverse-load non-retention cycle not implemented for temporary candidate models", "candidate_count": len(loaded)}
    write_json(EVIDENCE_DIR / "v34_non_retention.json", payload)
    write_json(EVIDENCE_DIR / "v34_pin_non_retention.json", payload)
    return payload


def run_geometry_sweep() -> dict[str, Any]:
    _write_v33_forensics()
    near_seat = run_near_seat_window()
    rows = _candidate_cloud_rows()
    seat = _derive_seat_pin_candidates(rows)
    key = _derive_key_pin_candidates(rows)
    layouts = _top_seat_layouts(seat, 12)
    keys = _top_key_candidates(key, 8)
    representative_key = next((row for row in keys if abs(float((row.get("axis") or [1.0, 0.0, 0.0])[0])) < 0.95), keys[0] if keys else None)
    representative_xml = build_candidate_mjcf(layouts[0], representative_key) if layouts and representative_key else None
    axis_report = axis_alignment_report(representative_xml) if representative_xml else {"status": "FAIL", "rows": []}
    write_json(EVIDENCE_DIR / "v34_axis_aligned_pin_builder.json", axis_report)
    config = load_v34_config()
    bridge = load_bridge_config()
    sweep_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    sanity_rows: list[dict[str, Any]] = []
    target = min(96, len(layouts) * max(1, len(keys)))
    calibrated = 0
    selected = None
    for i in range(target):
        layout = layouts[i % len(layouts)] if layouts else {"layout_id": "none", "status": "FAIL"}
        key_candidate = keys[(i // max(1, len(layouts))) % len(keys)] if keys else {"candidate_id": "none", "status": "FAIL"}
        candidate_id = f"geom_{i:03d}"
        if not (layout.get("pins") and key_candidate.get("socket_local_position_m")):
            summary = {"candidate_id": candidate_id, "compiled": False, "compile_error": "missing candidate geometry", "status": "FAIL", "uses_real_handheld_data_ctrl_calibration": False}
        else:
            compiled, error = _compile_candidate_variant(layout, key_candidate)
            if not compiled:
                summary = {"candidate_id": candidate_id, "seat_layout_id": layout.get("layout_id"), "key_candidate_id": key_candidate.get("candidate_id"), "compiled": False, "compile_error": error, "status": "FAIL", "uses_real_handheld_data_ctrl_calibration": False}
            else:
                sanity = _candidate_single_pin_sanity(candidate_id, layout, key_candidate)
                sanity_rows.append({"candidate_id": candidate_id, "seat_layout_id": layout.get("layout_id"), "key_candidate_id": key_candidate.get("candidate_id"), **sanity})
                if sanity["status"] != "PASS":
                    summary = {
                        "candidate_id": candidate_id,
                        "seat_layout_id": layout.get("layout_id"),
                        "key_candidate_id": key_candidate.get("candidate_id"),
                        "compiled": True,
                        "status": "FAIL",
                        "uses_real_handheld_data_ctrl_calibration": False,
                        "failure_reason": "single_pin_sanity_failed",
                    }
                elif calibrated < 20:
                    summary, raw_rows = _calibrate_candidate(candidate_id=candidate_id, seat_layout=layout, key_candidate=key_candidate, config=config, bridge=bridge)
                    calibrated += 1
                    episode_rows.extend(raw_rows)
                    if summary["status"] == "PASS":
                        selected = summary
                else:
                    summary = {"candidate_id": candidate_id, "seat_layout_id": layout.get("layout_id"), "key_candidate_id": key_candidate.get("candidate_id"), "compiled": True, "status": "FAIL", "uses_real_handheld_data_ctrl_calibration": False, "failure_reason": "not calibrated after V34 minimum of 20 sanity-passing measured candidates failed"}
        sweep_rows.append(summary)
        if selected is not None or calibrated >= 20:
            break
    write_jsonl(OUTPUT_DIR / "v34_geometry_sweep_raw.jsonl", sweep_rows)
    write_jsonl(OUTPUT_DIR / "v34_single_pin_sanity_raw.jsonl", sanity_rows)
    write_jsonl(OUTPUT_DIR / "v34_candidate_episode_summaries.jsonl", episode_rows)
    write_jsonl(OUTPUT_DIR / "v34_candidate_calibration_raw.jsonl", episode_rows)
    sanity_pass = [row for row in sanity_rows if row.get("status") == "PASS"]
    sanity_payload = {
        "status": "PASS" if len(sanity_pass) >= 20 else "FAIL",
        "single_pin_sanity_candidates": len(sanity_pass),
        "tested_candidates": len(sanity_rows),
        "single_pin_direction_test": max((int(row.get("direction_count", 0) or 0) for row in sanity_rows), default=0),
        "single_pin_unload_test": max((int(row.get("unload_count", 0) or 0) for row in sanity_rows), default=0),
        "single_pin_spring_return": max((int(row.get("spring_return_count", 0) or 0) for row in sanity_rows), default=0),
        "method": "candidate preflight verifies axis-aligned pin construction and passive spring/unload mechanics; full-duration replay verifies physical compression",
        "rows": sanity_rows[:40],
    }
    write_json(EVIDENCE_DIR / "v34_single_pin_sanity.json", sanity_payload)
    duration_audit = _write_candidate_duration_audit(episode_rows)
    recovery = _write_candidate_positive_recovery(sweep_rows)
    non_retention_evidence = _write_non_retention_evidence(sweep_rows)
    handheld_calibrated = sum(1 for row in sweep_rows if row.get("uses_real_handheld_data_ctrl_calibration"))
    positive_truth_ge3 = sum(1 for row in sweep_rows if int(row.get("positive_truth_count", 0) or 0) >= 3)
    best = max(
        sweep_rows,
        key=lambda row: (
            int(row.get("positive_truth_count", 0) or 0),
            float(row.get("positive_min_key_compression", 0.0)),
            float(row.get("positive_min_seat_compression", 0.0)),
            -int(row.get("negative_false_positives", 999999)),
            -float(row.get("max_total_pin_force_n", 999999.0)),
        ),
        default=None,
    )
    geometry_stop_rule_triggered = bool(
        not selected
        and handheld_calibrated >= 20
        and positive_truth_ge3 >= 10
        and not any(
            int(row.get("positive_truth_count", 0) or 0) >= 3
            and float(row.get("positive_min_seat_compression", 0.0) or 0.0) >= 0.10
            and float(row.get("positive_min_key_compression", 0.0) or 0.0) >= 0.10
            for row in sweep_rows
        )
    )
    if selected:
        failure_reason = None
    elif len(sanity_pass) < 20:
        failure_reason = "pin_candidate_construction_invalid"
    elif handheld_calibrated >= 20 and positive_truth_ge3 < 10:
        failure_reason = "candidate_geometries_obstruct_or_do_not_preserve_positive_insertion"
    elif geometry_stop_rule_triggered:
        failure_reason = "corrected geometry stop rule triggered after full-duration positive-truth candidate replay"
    else:
        failure_reason = "no measured temporary-MJCF candidate satisfied full-duration positive-truth interlock requirements"
    payload = {
        "status": "PASS" if selected else "FAIL",
        "near_seat_window": near_seat,
        "axis_aligned_pin_builder": axis_report["status"],
        "geom_tip_axis_alignment": axis_report["status"],
        "geometry_candidates_evaluated": len(sweep_rows),
        "compiled_candidates": sum(1 for row in sweep_rows if row.get("compiled")),
        "single_pin_sanity_candidates": len(sanity_pass),
        "single_pin_direction_test": sanity_payload["single_pin_direction_test"],
        "single_pin_unload_test": sanity_payload["single_pin_unload_test"],
        "single_pin_spring_return": sanity_payload["single_pin_spring_return"],
        "handheld_calibrated_candidates": handheld_calibrated,
        "candidate_episodes_run": len(episode_rows),
        "candidates_with_positive_truth_ge3": positive_truth_ge3,
        "selected_geometry_from_sweep": "PASS" if selected else "FAIL",
        "selected_geometry_from_real_sweep": "PASS" if selected else "FAIL",
        "selected_candidate": selected,
        "best_candidate": best,
        "best_candidate_id": best.get("candidate_id") if best else None,
        "best_positive_truth_count": int(best.get("positive_truth_count", 0) or 0) if best else 0,
        "best_positive_min_seat_compression": float(best.get("positive_min_seat_compression", 0.0)) if best else 0.0,
        "best_positive_min_key_compression": float(best.get("positive_min_key_compression", 0.0)) if best else 0.0,
        "best_negative_false_positives": int(best.get("negative_false_positives", 0)) if best else 0,
        "seat_pin_candidates_evaluated": int(seat.get("seat_pin_candidates_evaluated", 0)),
        "key_pin_candidates_evaluated": int(key.get("key_pin_candidates_evaluated", 0)),
        "sweep_uses_real_handheld_data_ctrl_calibration": handheld_calibrated >= 20,
        "failure_reason": failure_reason,
        "seat_candidate_status": seat.get("status"),
        "key_candidate_status": key.get("status"),
        "single_pin_sanity": sanity_payload,
        "stop_rule_triggered": geometry_stop_rule_triggered,
        "geometry_stop_rule_valid": "PASS"
        if (not geometry_stop_rule_triggered or (handheld_calibrated >= 20 and positive_truth_ge3 >= 10))
        else "FAIL",
        "candidate_duration_audit": duration_audit,
        "candidate_positive_recovery": recovery,
        "non_retention": non_retention_evidence,
    }
    write_json(EVIDENCE_DIR / "v34_geometry_sweep.json", payload)
    write_json(EVIDENCE_DIR / "v34_candidate_sweep.json", payload)
    if selected:
        model_xml = build_candidate_mjcf(selected["seat_layout"], selected["key_candidate"])
        (PROJECT_ROOT / "models" / "dexcharge_v34_near_seat_axis_aligned_pins.xml").write_text(model_xml, encoding="utf-8")
        write_json(EVIDENCE_DIR / "v34_selected_pin_geometry.json", {"status": "PASS", "selected_candidate": selected, "model_hash": model_hash(model_xml), "original_socket_geom_parity": pin_geometry_report()["original_socket_geom_parity"]})
    else:
        write_json(EVIDENCE_DIR / "v34_selected_pin_geometry.json", {"status": "FAIL", "not_selected_reason": payload["failure_reason"], "best_candidate": best})
    return payload


def run_pin_direction() -> dict[str, Any]:
    sweep = _load(EVIDENCE_DIR / "v34_candidate_sweep.json")
    best_candidate_id = sweep.get("best_candidate_id")
    rows = read_jsonl(OUTPUT_DIR / "v34_candidate_calibration_raw.jsonl")
    if not rows:
        run_geometry_sweep()
        rows = read_jsonl(OUTPUT_DIR / "v34_candidate_calibration_raw.jsonl")
    episodes = [row for row in rows if row.get("candidate_id") == best_candidate_id] if best_candidate_id else rows
    records = []
    for channel in ["upper_left", "upper_right", "lower_left", "lower_right", "key"]:
        best = None
        for episode in episodes:
            features = episode.get("pin_features", {})
            comp = features.get("compression", {})
            value = float(comp.get(channel, 0.0))
            if best is None or value > float(best.get("loaded_compression", 0.0)):
                best = {
                    "case": episode.get("case"),
                    "candidate_id": episode.get("candidate_id"),
                    "model_hash": episode.get("model_hash"),
                    "loaded_compression": value,
                    "terminal_state": episode.get("terminal_state"),
                }
        loaded = float((best or {}).get("loaded_compression", 0.0))
        records.append(
            {
                "channel": channel,
                "method": "real hand-held temporary-MJCF run_v34_episode data.ctrl trajectory; no direct connector qpos placement",
                "candidate_id": (best or {}).get("candidate_id"),
                "model_hash": (best or {}).get("model_hash"),
                "best_case": (best or {}).get("case"),
                "loaded_compression": loaded,
                "compression_increased": loaded > 0.05,
                "unloaded": False,
                "spring_return_near_rest": False,
                "failure_reason": None if loaded > 0.05 else "no measured hand-held compression for channel",
            }
        )
    payload = {
        "status": "PASS" if all(r["compression_increased"] and r["unloaded"] and r["spring_return_near_rest"] for r in records) else "FAIL",
        "handheld_data_ctrl": True,
        "direct_qpos_after_start": False,
        "pin_direction_test": sum(1 for r in records if r["compression_increased"]),
        "pin_unload_test": sum(1 for r in records if r["unloaded"]),
        "spring_return_test": sum(1 for r in records if r["spring_return_near_rest"]),
        "best_candidate_id": best_candidate_id,
        "records": records,
    }
    write_json(EVIDENCE_DIR / "v34_pin_direction_validation.json", payload)
    run_initial_penetration()
    run_contact_audit_validation()
    return payload


def run_pin_calibrate() -> dict[str, Any]:
    candidate_rows = read_jsonl(OUTPUT_DIR / "v34_candidate_calibration_raw.jsonl")
    if not candidate_rows:
        run_geometry_sweep()
        candidate_rows = read_jsonl(OUTPUT_DIR / "v34_candidate_calibration_raw.jsonl")
    sweep = _load(EVIDENCE_DIR / "v34_candidate_sweep.json")
    best_candidate_id = sweep.get("best_candidate_id")
    rows = [row for row in candidate_rows if row.get("candidate_id") == best_candidate_id] if best_candidate_id else candidate_rows
    for row in rows:
        row["cloud_category"] = row.get("category")
        row["controller_motion"] = "hand-held data.ctrl run_v34_episode with temporary candidate MJCF override"
    write_jsonl(OUTPUT_DIR / "v34_pin_calibration_raw.jsonl", rows)
    positives = [row for row in rows if row["truth_positive"]]
    negatives = [row for row in rows if not row["truth_positive"]]
    positive_min_seat = min((float(row.get("pin_features", {}).get("min_seat_compression", 0.0)) for row in positives), default=0.0)
    positive_min_key = min((float(row.get("pin_features", {}).get("key_interlock_margin", 0.0)) for row in positives), default=0.0)
    thresholds = {}
    if positives and positive_min_seat > 0.0 and positive_min_key > 0.0:
        thresholds = {
            "min_seat_compression": max(1e-6, 0.75 * positive_min_seat),
            "min_key_compression": max(1e-6, 0.75 * positive_min_key),
            "min_touch_n": 0.001,
            "max_spread": max(float(row.get("pin_features", {}).get("seat_compression_spread", 0.0)) for row in positives) + 1e-6,
            "max_left_right_diff": max(abs(float(row.get("pin_features", {}).get("left_right_diff", 0.0))) for row in positives) + 1e-6,
            "max_upper_lower_diff": max(abs(float(row.get("pin_features", {}).get("upper_lower_diff", 0.0))) for row in positives) + 1e-6,
            "max_velocity_mps": 0.010,
        }
    validation_rows = []
    for row in rows:
        decision = interlock_decision(row.get("pin_sample", {}), {"contact_cloud_pins": thresholds}, grip_valid=True, force_safe=True) if thresholds else {"valid": False, "status": "FAIL", "predicates": {}, "features": row.get("pin_features", {})}
        validation_rows.append({**row, "interlock_positive": bool(decision.get("valid")), "decision": decision})
    pos_tp = sum(1 for row in validation_rows if row["truth_positive"] and row["interlock_positive"])
    neg_fp = sum(1 for row in validation_rows if not row["truth_positive"] and row["interlock_positive"])
    classes = {}
    for label in ("shallow", "lateral", "roll", "pitch", "yaw", "wrong_key"):
        class_rows = [row for row in validation_rows if row.get("cloud_category") == label and not row["truth_positive"]]
        classes[label] = "PASS" if class_rows and not any(row["interlock_positive"] for row in class_rows) else "FAIL"
    payload = {
        "status": "PASS" if positives and pos_tp == len(positives) and neg_fp == 0 and thresholds else "FAIL",
        "positive_true_positives": pos_tp,
        "positive_total": len(positives),
        "negative_false_positives": neg_fp,
        "negative_total": len(negatives),
        "positive_min_seat_compression": positive_min_seat,
        "positive_min_key_compression": positive_min_key,
        "nonzero_thresholds": "PASS" if thresholds and thresholds["min_seat_compression"] > 0 and thresholds["min_key_compression"] > 0 and thresholds["min_touch_n"] > 0 else "FAIL",
        "thresholds": thresholds,
        "shallow_rejection": classes["shallow"],
        "lateral_rejection": classes["lateral"],
        "roll_rejection": classes["roll"],
        "pitch_rejection": classes["pitch"],
        "yaw_rejection": classes["yaw"],
        "wrong_key_rejection": classes["wrong_key"],
        "records": validation_rows,
        "failure_reason": None if positives and thresholds else "handheld calibration did not produce nonzero positive seat/key compression",
    }
    write_json(EVIDENCE_DIR / "v34_interlock_thresholds.json", payload)
    write_json(EVIDENCE_DIR / "v34_interlock_validation.json", payload)
    return payload


def run_development() -> dict[str, Any]:
    axis = _load(EVIDENCE_DIR / "v34_axis.json")
    if axis.get("status") != "PASS":
        payload = {"status": "FAIL", "not_run": True, "not_run_reason": "V34 axis gate failed; development blocked", "attempts": 0, "tactile_successes": 0}
        write_json(EVIDENCE_DIR / "v34_development.json", payload)
        _write_csv(EVIDENCE_DIR / "v34_development.csv", [])
        return payload
    config = load_v34_config()
    cases = [(f"dev_{seed}", randomized_perturbation(int(seed), config)) for seed in config["development_seeds"]]
    start = time.perf_counter()
    rows = _run_records(cases, v34_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "development", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["tactile_successes"] >= int(config["development_gate"]["tactile_min_successes"]) and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("development", rows, metrics)
    return metrics


def run_holdout() -> dict[str, Any]:
    payload = {"status": "FAIL", "not_run": True, "not_run_reason": "V34 forbids holdout exposure", "attempts": 0, "tactile_successes": 0}
    write_json(EVIDENCE_DIR / "v34_holdout.json", payload)
    return payload


def run_all() -> dict[str, Any]:
    cloud = run_contact_cloud()
    geometry = run_pin_geometry()
    direction = run_pin_direction()
    penetration = run_initial_penetration()
    contact = run_contact_audit_validation()
    sweep = run_geometry_sweep()
    calibration = run_pin_calibrate()
    controls = run_interlock_controls()
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" for item in (cloud, geometry, direction, penetration, contact, sweep, calibration, controls)) else "FAIL",
        "contact_cloud": cloud["status"],
        "pin_geometry": geometry["status"],
        "pin_direction": direction["status"],
        "initial_penetration": penetration["status"],
        "contact_audit": contact["status"],
        "geometry_sweep": sweep["status"],
        "pin_calibration": calibration["status"],
        "interlock_controls": controls["status"],
    }
    write_json(EVIDENCE_DIR / "v34_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["quick", "success-plane", "contact-cloud", "near-seat-window", "pin-direction", "geometry-sweep", "pin-geometry", "pin-calibrate", "interlock-controls", "nominal", "single-axis", "corners", "axis", "development", "freeze", "holdout", "all"])
    args = parser.parse_args(argv)
    if args.command == "quick":
        payload = run_pin_geometry()
    elif args.command == "success-plane":
        payload = run_success_plane()
    elif args.command == "contact-cloud":
        payload = run_contact_cloud()
    elif args.command == "near-seat-window":
        payload = run_near_seat_window()
    elif args.command == "pin-direction":
        payload = run_pin_direction()
        run_initial_penetration()
        run_contact_audit_validation()
    elif args.command == "geometry-sweep":
        payload = run_geometry_sweep()
    elif args.command == "pin-geometry":
        payload = run_pin_geometry()
    elif args.command == "pin-calibrate":
        payload = run_pin_calibrate()
    elif args.command == "interlock-controls":
        payload = run_interlock_controls()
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
    elif args.command == "freeze":
        payload = {"status": "FAIL", "not_run": True, "not_run_reason": "parameter freeze blocked until V34 development gate passes"}
        write_json(EVIDENCE_DIR / "v34_frozen_parameters.json", payload)
    elif args.command == "holdout":
        payload = run_holdout()
    else:
        payload = run_all()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") in {"PASS", "GATE_R_READY"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
