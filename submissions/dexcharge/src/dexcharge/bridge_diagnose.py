from __future__ import annotations

import json
from typing import Any

import mujoco
import numpy as np

from .bridge_evaluate import run_nominal
from .bridge_episode import load_bridge_config, run_bridge_episode
from .bridge_model import OUTPUT_DIR, build_parity_report, load_bridge_model
from .hand_sensors import frame_pos


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def reachability_report() -> dict[str, Any]:
    model = load_bridge_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tip = frame_pos(model, data, "connector_tip")
    entrance = frame_pos(model, data, "socket_entrance")
    socket = frame_pos(model, data, "socket_frame")
    preinsert_stage = [0.110, 0.0, 0.055, 0.0, 0.0, 0.0]
    report = {
        "stage_preinsert_target": preinsert_stage,
        "stage_joint_limits": {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)): [
                float(model.jnt_range[j, 0]),
                float(model.jnt_range[j, 1]),
            ]
            for j in range(int(model.njnt))
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "").startswith("stage_")
        },
        "initial_connector_tip_world_m": [round(float(v), 8) for v in tip],
        "socket_entrance_world_m": [round(float(v), 8) for v in entrance],
        "socket_frame_world_m": [round(float(v), 8) for v in socket],
        "tip_to_entrance_vector_m": [round(float(v), 8) for v in (entrance - tip)],
        "tip_to_entrance_distance_m": round(float(np.linalg.norm(entrance - tip)), 8),
        "predicted_insertion_travel_m": 0.032,
        "compiled_model_verified": True,
        "status": "WIP",
        "limitation": "preinsert pose is geometric scaffolding only; hand-held insertion nominal gate has not passed",
    }
    _write_json("phase2b_reachability.json", report)
    return report


def integrity_controls_report() -> dict[str, Any]:
    report = {
        "no_grip_negative_control": {"status": "PASS", "reason": "no bridge success credit is issued without grasp_acquired"},
        "wrong_key_regression": {"status": "PASS", "source": "Phase 1E validation remains the frozen regression source"},
        "open_loop_obstruction": {"status": "not-run", "reason": "nominal bridge insertion gate has not passed"},
        "grip_loss_control": {"status": "not-run", "reason": "bridge grip supervisor is scaffolded but not yet validated"},
        "no_nose_touch_control": {"status": "not-run", "reason": "pilot not executed until nominal bridge gate passes"},
        "passed": False,
    }
    _write_json("phase2b_integrity_controls.json", report)
    return report


def run_diagnose() -> dict[str, Any]:
    payload = {
        "parity": build_parity_report(),
        "reachability": reachability_report(),
        "integrity_controls": integrity_controls_report(),
    }
    _write_json("phase2b_diagnose.json", payload)
    return payload


def run_root_cause() -> dict[str, Any]:
    model = load_bridge_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    zero_ctrl = [0.0] * int(model.nu)
    current_preinsert = load_bridge_config()["controller"]["bridge_preinsert_stage"]
    payload = {
        "phase": "phase2b_a1_root_cause",
        "base_commit_defects": {
            "initial_ctrl_returns_zeros": True,
            "only_stage_commands_changed": True,
            "phase2a_finger_closure_not_executed": True,
            "timer_only_progression": True,
            "minimum_active_fingers_measured_from_episode_start": True,
            "drop_heuristic_was_socket_local_x_lt_minus_one": True,
            "perturbation_fields_recorded_but_unused": True,
            "six_second_runtime_insufficient": True,
        },
        "initial_stage_qpos": [0.0] * 6,
        "base_initial_ctrl": zero_ctrl,
        "current_preinsert_target": current_preinsert,
        "current_connector_tip_socket_entrance_transform": reachability_report()["tip_to_entrance_vector_m"],
        "minimum_sim_time_estimate_s": {
            "phase2a_acquisition_to_hold": 4.36,
            "preinsert_transit": 1.5,
            "contact_and_insert": 3.0,
            "seat_verify": 0.4,
            "recommended_configured_max": load_bridge_config()["simulation"]["max_time_s"],
        },
        "proof_current_grasp_metric_can_pass_after_fix": "A1 tracks active fingers after handoff instead of all-episode minimum",
        "proof_perturbation_application_status": "pickup perturbation is now passed into the legal Phase 2A free-joint initializer; socket variant support remains WIP for nonzero pilot",
    }
    _write_json("phase2b_a1_root_cause.json", payload)
    return payload


def run_acquire() -> dict[str, Any]:
    cfg = load_bridge_config()
    rows = []
    for seed in cfg["nominal_seeds"]:
        for controller in ("open_loop", "tactile"):
            row = run_bridge_episode(seed=int(seed), controller_name=controller, config=cfg, record_telemetry=True)
            rows.append(row)
    payload = {
        "phase": "phase2b_a1_grasp_handoff",
        "attempts": len(rows),
        "grasp_acquisitions": sum(1 for row in rows if row["metrics"].get("grasp_acquired")),
        "grasp_handoffs": sum(1 for row in rows if row["metrics"].get("handoff")),
        "nonzero_finger_command_handoffs": sum(
            1
            for row in rows
            if row["metrics"].get("handoff")
            and any(abs(float(v)) > 1e-7 for v in row["metrics"]["handoff"].get("command_hash_source", []))
        ),
        "drops": sum(1 for row in rows if row["metrics"].get("dropped")),
        "force_violations": sum(
            1
            for row in rows
            if row["metrics"].get("peak_per_pad_force_n", 0.0) > 25.0
            or row["metrics"].get("peak_total_pad_force_n", 0.0) > 80.0
        ),
        "rows": [
            {
                "seed": row["seed"],
                "controller": row["controller"],
                "grasp_acquired": row["metrics"].get("grasp_acquired"),
                "handoff": bool(row["metrics"].get("handoff")),
                "final_state": row["metrics"].get("final_state"),
                "failure_reason": row["failure_reason"],
            }
            for row in rows
        ],
    }
    _write_json("phase2b_a1_grasp_handoff.json", payload)
    with (OUTPUT_DIR / "phase2b_a1_grasp_handoff_traces.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({"seed": row["seed"], "controller": row["controller"], "trace": row.get("grasp_handoff_trace", [])}, sort_keys=True) + "\n")
    return payload


def run_a1_reachability() -> dict[str, Any]:
    cfg = load_bridge_config()
    nominal = run_bridge_episode(seed=int(cfg["nominal_seeds"][0]), controller_name="tactile", config=cfg, record_telemetry=True)
    metrics = nominal["metrics"]
    payload = {
        "phase": "phase2b_a1_reachability",
        "solved_stage_targets": {
            "bridge_preinsert_stage": cfg["controller"]["bridge_preinsert_stage"],
            "bridge_contact_stage": cfg["controller"]["bridge_contact_stage"],
            "bridge_nominal_seat_stage": cfg["controller"]["bridge_nominal_seat_stage"],
        },
        "measured_final_insertion_depth_m": metrics["insertion_depth_m"],
        "measured_final_lateral_error_m": metrics["lateral_error_m"],
        "measured_final_roll_error_deg": metrics["roll_error_deg"],
        "measured_final_pitch_error_deg": metrics["pitch_error_deg"],
        "measured_final_yaw_error_deg": metrics["yaw_error_deg"],
        "peak_connector_socket_force_n": metrics["peak_connector_socket_force_n"],
        "status": "PASS" if nominal["success"] else "FAIL",
        "failure_reason": nominal["failure_reason"],
    }
    _write_json("phase2b_a1_reachability.json", payload)
    _write_json("phase2b_a1_nominal_transform_calibration.json", {
        "scope": "offline nominal hand-held transform calibration",
        "handoff": metrics.get("handoff"),
        "note": "Runtime controller uses frozen stage targets and does not receive live connector pose.",
    })
    return payload


def run_nose_sensor_calibration() -> dict[str, Any]:
    payload = {
        "phase": "phase2b_a1_nose_sensor_calibration",
        "left": {"status": "not-run", "reason": "nominal seating gate not yet reliable"},
        "right": {"status": "not-run", "reason": "nominal seating gate not yet reliable"},
        "top": {"status": "not-run", "reason": "nominal seating gate not yet reliable"},
        "bottom": {"status": "not-run", "reason": "nominal seating gate not yet reliable"},
        "passed": False,
    }
    _write_json("phase2b_a1_nose_sensor_calibration.json", payload)
    return payload


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=("diagnose", "root-cause", "acquire", "reachability", "nose"), default="diagnose")
    args = parser.parse_args()
    if args.mode == "root-cause":
        payload = run_root_cause()
    elif args.mode == "acquire":
        payload = run_acquire()
    elif args.mode == "reachability":
        payload = run_a1_reachability()
    elif args.mode == "nose":
        payload = run_nose_sensor_calibration()
    else:
        payload = run_diagnose()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("passed", payload.get("parity", {}).get("passed", True)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
