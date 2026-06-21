from __future__ import annotations

import argparse
import json
import math
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import hand_names
from .config import PROJECT_ROOT
from .grasp_controller import pose
from .grasp_episode import (
    initialize_episode_state,
    load_hand_config,
    nominal_randomization,
    run_grasp_episode,
)
from .hand_model import HANDLE_RADIUS, PAD_RADIUS, load_hand_model, model_counts
from .hand_sensors import contact_audit, fingertip_touches, frame_pos, id_for


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _contacts_with_dist(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(data.ncon):
        contact = data.contact[i]
        rows.append(
            {
                "geom1": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
                "geom2": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
                "dist_m": float(contact.dist),
            }
        )
    return rows


def _set_stage_and_fingers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stage: list[float],
    fingers: np.ndarray,
) -> None:
    for joint_name, value in zip(hand_names.STAGE_JOINTS, stage):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    for joint_name, value in zip(hand_names.FINGER_JOINTS, fingers):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    data.ctrl[:] = np.array(stage + list(fingers), dtype=float)
    mujoco.mj_forward(model, data)


def _site_aabb(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> tuple[np.ndarray, np.ndarray]:
    site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    center = np.array(data.site_xpos[site_id], dtype=float)
    half = np.array(model.site_size[site_id], dtype=float)
    return center - half, center + half


def _overlap_volume(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    span = np.maximum(0.0, hi - lo)
    return float(np.prod(span))


def _handle_surface_distance(point: np.ndarray) -> float:
    x = min(max(float(point[0]), -0.058), -0.006)
    axis_point = np.array([x, 0.0, 0.100], dtype=float)
    return float(np.linalg.norm(point - axis_point) - (HANDLE_RADIUS + PAD_RADIUS))


def initial_contacts_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(900))
    initial_contacts = _contacts_with_dist(model, data)
    initial_penetration = max((max(0.0, -row["dist_m"]) for row in initial_contacts), default=0.0)
    settle_steps = int(round(float(cfg["simulation"]["passive_settle_s"]) / float(cfg["simulation"]["timestep_s"])))
    samples: list[dict[str, Any]] = []
    floor_contact = False
    cradle_contact = False
    max_force = 0.0
    start_pos = frame_pos(model, data, "connector_frame")
    for step in range(settle_steps):
        mujoco.mj_step(model, data)
        audit = contact_audit(model, data)
        floor_contact = floor_contact or any("floor" in (pair["geom1"], pair["geom2"]) for pair in audit.pairs)
        cradle_contact = cradle_contact or audit.connector_cradle_contact
        max_force = max(max_force, max((float(pair["normal_force_n"]) for pair in audit.pairs), default=0.0))
        if step % 50 == 0:
            samples.append(
                {
                    "time_s": round(float(data.time), 5),
                    "connector_pos": [round(float(v), 7) for v in frame_pos(model, data, "connector_frame")],
                    "contact_pairs": audit.pairs[:8],
                }
            )
    end_pos = frame_pos(model, data, "connector_frame")
    return {
        "initial_contacts_after_mj_forward": initial_contacts,
        "max_initial_penetration_m": initial_penetration,
        "max_initial_penetration_mm": round(initial_penetration * 1000.0, 6),
        "settle_samples": samples,
        "settled_connector_pos": [round(float(v), 7) for v in end_pos],
        "settled_center_displacement_m": round(float(np.linalg.norm(end_pos - start_pos)), 8),
        "floor_contact_during_settle": floor_contact,
        "cradle_contact_during_settle": cradle_contact,
        "peak_settle_contact_force_n": round(max_force, 6),
        "suspected_penetration_check": {
            "connector_handle_radius_m": 0.0118,
            "cradle_rail_radius_m": 0.0028,
            "rail_y_offset_m": 0.0104,
            "connector_rail_z_center_difference_m": round(float(start_pos[2] - 0.089), 6),
        },
    }


def settle_test() -> dict[str, Any]:
    cfg = load_hand_config()
    results: list[dict[str, Any]] = []
    for repeat in range(5):
        report = initial_contacts_report()
        passed = (
            report["max_initial_penetration_mm"] <= 0.05
            and not report["floor_contact_during_settle"]
            and report["cradle_contact_during_settle"]
            and report["settled_center_displacement_m"] <= 0.005
            and report["peak_settle_contact_force_n"] <= 10.0
        )
        results.append({"repeat": repeat + 1, "passed": passed, **report})
    summary = {
        "gate": "N0_passive_settle",
        "successes": sum(1 for row in results if row["passed"]),
        "attempts": len(results),
        "max_initial_penetration_mm": max(row["max_initial_penetration_mm"] for row in results),
        "peak_settle_contact_force_n": max(row["peak_settle_contact_force_n"] for row in results),
        "floor_contact_count": sum(1 for row in results if row["floor_contact_during_settle"]),
        "results": results,
        "passed": all(row["passed"] for row in results),
        "config_passive_settle_s": cfg["simulation"]["passive_settle_s"],
    }
    _write_json("phase2a_r1_initial_contacts.json", initial_contacts_report())
    _write_json("phase2a_r1_settle_results.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fingertip_layout_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(901))
    stage = cfg["controller"]["stage_pregrasp"]
    pose_names = [
        "hand_home_open_pose",
        "hand_pregrasp_open_pose",
        "hand_precontact_pose",
        "hand_baseline_contact_pose",
        "hand_adaptive_initial_contact_pose",
    ]
    poses: dict[str, Any] = {}
    for name in pose_names:
        _set_stage_and_fingers(model, data, stage, pose(cfg["controller"], name))
        digit_rows: dict[str, Any] = {}
        for digit in hand_names.DIGITS:
            site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, f"{digit}_tip_site")
            geom_id = id_for(model, mujoco.mjtObj.mjOBJ_GEOM, f"{digit}_pad")
            site_pos = np.array(data.site_xpos[site_id], dtype=float)
            geom_pos = np.array(data.geom_xpos[geom_id], dtype=float)
            digit_rows[digit] = {
                "site_center": [round(float(v), 7) for v in site_pos],
                "pad_center": [round(float(v), 7) for v in geom_pos],
                "handle_surface_distance_m": round(_handle_surface_distance(site_pos), 7),
            }
        aabbs = {digit: _site_aabb(model, data, f"{digit}_tip_site") for digit in hand_names.DIGITS}
        overlaps = [
            {
                "pair": [a, b],
                "overlap_volume_m3": _overlap_volume(aabbs[a], aabbs[b]),
            }
            for a, b in combinations(hand_names.DIGITS, 2)
        ]
        poses[name] = {"digits": digit_rows, "touch_site_overlaps": overlaps}
    contact_pose = poses["hand_baseline_contact_pose"]["digits"]
    non_thumb_x = [contact_pose[digit]["site_center"][0] for digit in ("index", "middle", "ring", "little")]
    separations = [abs(non_thumb_x[i + 1] - non_thumb_x[i]) for i in range(len(non_thumb_x) - 1)]
    open_clearances = [
        row["handle_surface_distance_m"] for row in poses["hand_home_open_pose"]["digits"].values()
    ]
    precontact_clearances = [
        row["handle_surface_distance_m"] for row in poses["hand_precontact_pose"]["digits"].values()
    ]
    report = {
        "poses": poses,
        "minimum_non_thumb_station_separation_m": min(separations),
        "minimum_non_thumb_station_separation_mm": round(min(separations) * 1000.0, 3),
        "touch_site_overlap_pairs": sum(
            1
            for overlap in poses["hand_baseline_contact_pose"]["touch_site_overlaps"]
            if overlap["overlap_volume_m3"] > 0.0
        ),
        "open_min_handle_clearance_m": min(open_clearances),
        "open_min_handle_clearance_mm": round(min(open_clearances) * 1000.0, 3),
        "precontact_clearance_min_m": min(precontact_clearances),
        "precontact_clearance_max_m": max(precontact_clearances),
        "precontact_clearance_range_mm": [
            round(min(precontact_clearances) * 1000.0, 3),
            round(max(precontact_clearances) * 1000.0, 3),
        ],
        "passed": min(separations) >= 0.010 and min(open_clearances) >= 0.004,
    }
    _write_json("phase2a_r1_fingertip_layout.json", report)
    return report


def closure_sweep_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(902))
    stage = cfg["controller"]["stage_pregrasp"]
    rows: list[dict[str, Any]] = []
    for digit in hand_names.DIGITS:
        sl_start = hand_names.DIGITS.index(digit) * 4
        sign = -1.0 if digit == "thumb" else 1.0
        previous_distance = None
        for close in (0.0, 0.004, 0.008, 0.012, 0.016):
            fingers = pose(cfg["controller"], "hand_home_open_pose")
            fingers[sl_start + 1] = sign * close
            fingers[sl_start + 3] = sign * min(close * 0.35, 0.006)
            _set_stage_and_fingers(model, data, stage, fingers)
            site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, f"{digit}_tip_site")
            site_pos = np.array(data.site_xpos[site_id], dtype=float)
            distance = _handle_surface_distance(site_pos)
            rows.append(
                {
                    "digit": digit,
                    "close_target_m": close,
                    "tip_position": [round(float(v), 7) for v in site_pos],
                    "signed_handle_surface_distance_m": round(distance, 7),
                    "moves_toward_handle": None if previous_distance is None else distance < previous_distance,
                    "joint_limit_margin_m": round(max(0.0, 0.016 - close), 7),
                    "connector_penetration_by_aabb": distance < -0.001,
                }
            )
            previous_distance = distance
    by_digit = {
        digit: all(row["moves_toward_handle"] in (None, True) for row in rows if row["digit"] == digit)
        for digit in hand_names.DIGITS
    }
    report = {"rows": rows, "closure_direction": by_digit, "passed": all(by_digit.values())}
    _write_json("phase2a_r1_closure_sweep.json", report)
    return report


def stage_timing_report() -> dict[str, Any]:
    cfg = load_hand_config()["controller"]
    limits = cfg["command_rate_limits"]
    control_dt = load_hand_config()["simulation"]["control_dt_s"]
    stages = ["stage_home", "stage_pregrasp", "stage_lift", "stage_transport", "stage_handoff"]
    rows: list[dict[str, Any]] = []
    for a, b in zip(stages, stages[1:]):
        delta = np.abs(np.array(cfg[b], dtype=float) - np.array(cfg[a], dtype=float))
        per_tick = np.array(
            [
                limits["stage_x"],
                limits["stage_y"],
                limits["stage_z"],
                limits["stage_roll"],
                limits["stage_pitch"],
                limits["stage_yaw"],
            ],
            dtype=float,
        )
        ticks = int(np.ceil(np.max(delta / np.maximum(per_tick, 1e-9))))
        rows.append({"from": a, "to": b, "minimum_travel_time_s": round(ticks * control_dt, 4)})
    report = {"rows": rows}
    _write_json("phase2a_r1_stage_timing.json", report)
    return report


def sensor_calibration_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    results: dict[str, Any] = {}
    contact_pose = pose(cfg["controller"], "hand_baseline_contact_pose")
    home = pose(cfg["controller"], "hand_home_open_pose")
    dt = float(cfg["simulation"]["timestep_s"])
    control_steps = max(1, int(round(float(cfg["simulation"]["control_dt_s"]) / dt)))
    for digit in hand_names.DIGITS:
        data = mujoco.MjData(model)
        initialize_episode_state(model, data, cfg, nominal_randomization(920 + hand_names.DIGITS.index(digit)))
        for _ in range(int(round(float(cfg["simulation"]["passive_settle_s"]) / dt))):
            mujoco.mj_step(model, data)
        stage = np.array(cfg["controller"]["stage_pregrasp"], dtype=float)
        fingers = home.copy()
        target = home.copy()
        sl = slice(hand_names.DIGITS.index(digit) * 4, hand_names.DIGITS.index(digit) * 4 + 4)
        target[sl] = contact_pose[sl]
        max_touch = {d: 0.0 for d in hand_names.DIGITS}
        peak_force = 0.0
        pad_pair = False
        pairs: list[dict[str, Any]] = []
        for step in range(350):
            if step % control_steps == 0:
                fingers = fingers + np.clip(target - fingers, -0.00035, 0.00035)
                data.ctrl[:] = np.array(list(stage) + list(fingers), dtype=float)
            mujoco.mj_step(model, data)
            touches = fingertip_touches(model, data)
            for key, value in touches.items():
                max_touch[key] = max(max_touch[key], float(value))
            audit = contact_audit(model, data)
            peak_force = max(peak_force, float(audit.per_pad_contact_force[digit]))
            for pair in audit.pad_connector_contact_pairs:
                if f"{digit}_pad" in pair and "connector_" in pair:
                    pad_pair = True
                    pairs.append(pair)
        dominant = max(max_touch.items(), key=lambda item: item[1])[0]
        expected = max_touch[digit]
        other_max = max(value for key, value in max_touch.items() if key != digit)
        passed = expected > 0.0 and dominant == digit and pad_pair and peak_force <= 15.0 and expected > other_max
        results[digit] = {
            "expected_sensor": f"touch_{digit}",
            "max_touches_n": {key: round(value, 6) for key, value in max_touch.items()},
            "dominant_sensor": f"touch_{dominant}",
            "expected_touch_n": round(expected, 6),
            "largest_other_touch_n": round(other_max, 6),
            "expected_pad_connector_pair_present": pad_pair,
            "peak_actual_pad_force_n": round(peak_force, 6),
            "physical_contact_pairs": pairs[:10],
            "status": "PASS" if passed else "FAIL",
        }
    payload = {
        "scope": "phase2a_r1_physical_one_digit_calibration",
        "records": results,
        "all_passed": all(row["status"] == "PASS" for row in results.values()),
    }
    _write_json("phase2a_sensor_calibration.json", payload)
    return payload


def diagnose() -> dict[str, Any]:
    layout = fingertip_layout_report()
    closure = closure_sweep_report()
    stage_timing = stage_timing_report()
    calibration = sensor_calibration_report()
    root = {
        "initial_contacts": initial_contacts_report(),
        "fingertip_layout_summary": layout,
        "closure_sweep_summary": closure,
        "stage_timing_summary": stage_timing,
        "sensor_calibration_summary": calibration,
        "root_cause": [
            "Initial front cradle rail/body contacts from the WIP design were converted to open saddle support.",
            "Current nominal grasp still fails because pad normal force and contact persistence do not lift the free connector clear of the cradle.",
            "No attachment, equality, tendon, weld, or connector pose mutation is used.",
        ],
    }
    kinematic = {
        "stage_timing": stage_timing,
        "fingertip_layout": layout,
        "closure_sweep": closure,
        "pregrasp_pose_source": "computed from current model/site positions at controller stage_pregrasp",
    }
    contact = {
        "scope": "phase2a_r1_nominal_recovery",
        "initial_contacts": root["initial_contacts"],
        "sensor_calibration": calibration,
        "stale_evidence": False,
    }
    _write_json("phase2a_r1_root_cause.json", root)
    _write_json("phase2a_r1_kinematic_reach.json", kinematic)
    _write_json("phase2a_contact_audit.json", contact)
    tuning = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "phase2a_r1_nominal_recovery",
        "changes": [
            "shortened fingertip pads and touch sites",
            "distributed non-thumb contact stations along handle X",
            "added vertical opposing pad offsets",
            "replaced front rail clamp with open saddle support",
            "separated touch signal from mj_contactForce pad force",
        ],
        "result": "NO-GO pending stronger physical nominal lift",
    }
    with (OUTPUT_DIR / "phase2a_tuning_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(tuning, sort_keys=True) + "\n")
    print(json.dumps(root, indent=2, sort_keys=True))
    return root


def nominal() -> dict[str, Any]:
    cfg = load_hand_config()
    records: list[dict[str, Any]] = []
    for repeat in range(3):
        seed = 1000 + repeat
        rand = nominal_randomization(seed)
        records.append(run_grasp_episode(seed=seed, controller_name="baseline", config=cfg, randomization_override=rand, record_telemetry=True))
        records.append(run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg, randomization_override=rand, record_telemetry=True))
    baseline = [row for row in records if row["controller"] == "OpenLoopGraspBaseline"]
    adaptive = [row for row in records if row["controller"] == "AdaptiveTactileGraspController"]
    max_force = max((float(row["metrics"]["peak_actual_pad_force_n"]) for row in records), default=0.0)
    max_total = max((float(row["metrics"]["peak_total_actual_pad_force_n"]) for row in records), default=0.0)
    tug_successes = sum(1 for row in records if row["success"] and row["metrics"]["tug_survived"])
    summary = {
        "gate": "phase2a_r1_nominal",
        "baseline_successes": sum(1 for row in baseline if row["success"]),
        "adaptive_successes": sum(1 for row in adaptive if row["success"]),
        "baseline_attempts": len(baseline),
        "adaptive_attempts": len(adaptive),
        "baseline_drops": sum(1 for row in baseline if row["metrics"]["object_dropped"]),
        "adaptive_drops": sum(1 for row in adaptive if row["metrics"]["object_dropped"]),
        "max_actual_pad_force_n": round(max_force, 6),
        "max_total_actual_pad_force_n": round(max_total, 6),
        "tug_successes": tug_successes,
        "successful_nominal_episodes": sum(1 for row in records if row["success"]),
        "records": [
            {
                "seed": row["seed"],
                "controller": row["controller"],
                "success": row["success"],
                "failure_reason": row["failure_reason"],
                "metrics": row["metrics"],
            }
            for row in records
        ],
    }
    summary["passed"] = summary["baseline_successes"] == 3 and summary["adaptive_successes"] == 3
    _write_json("phase2a_r1_nominal_results.json", summary)
    _write_json(
        "phase2a_tug_results.json",
        {
            "scope": "phase2a_r1_nominal_recovery",
            "executed_after_successful_lift": False,
            "reason": "nominal lift gate failed before a valid tug trial",
            "nominal_tug_successes": tug_successes,
            "requested_tug_force_n": cfg["success"]["tug_force_n"],
            "requested_tug_duration_s": cfg["success"]["tug_duration_s"],
            "records": [
                {
                    "seed": row["seed"],
                    "controller": row["controller"],
                    "success": row["success"],
                    "failure_reason": row["failure_reason"],
                    "tug_active_time_s": row["metrics"]["tug_active_time_s"],
                    "tug_survived": row["metrics"]["tug_survived"],
                }
                for row in records
            ],
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def pilot() -> dict[str, Any]:
    nominal_path = OUTPUT_DIR / "phase2a_r1_nominal_results.json"
    if not nominal_path.exists() or not json.loads(nominal_path.read_text(encoding="utf-8")).get("passed", False):
        summary = {
            "executed": False,
            "reason": "nominal gates did not pass; pilot intentionally not run",
            "baseline_successes": "not-run",
            "adaptive_successes": "not-run",
            "paired_improvement": "not-run",
            "adaptive_drops": "not-run",
            "hard_force_violations": "not-run",
        }
        _write_json("phase2a_r1_pilot_results.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return summary
    cfg = load_hand_config()
    rows: list[dict[str, Any]] = []
    for seed in cfg["pilot_seeds"]:
        rows.append(run_grasp_episode(seed=seed, controller_name="baseline", config=cfg, record_telemetry=False))
        rows.append(run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg, record_telemetry=False))
    baseline = [row for row in rows if row["controller"] == "OpenLoopGraspBaseline"]
    adaptive = [row for row in rows if row["controller"] == "AdaptiveTactileGraspController"]
    by_seed = {seed: {} for seed in cfg["pilot_seeds"]}
    for row in rows:
        by_seed[row["seed"]][row["controller"]] = row
    improvement = sum(
        1
        for pair in by_seed.values()
        if pair["AdaptiveTactileGraspController"]["success"] and not pair["OpenLoopGraspBaseline"]["success"]
    )
    summary = {
        "executed": True,
        "baseline_successes": sum(1 for row in baseline if row["success"]),
        "adaptive_successes": sum(1 for row in adaptive if row["success"]),
        "paired_improvement": improvement,
        "adaptive_drops": sum(1 for row in adaptive if row["metrics"]["object_dropped"]),
        "hard_force_violations": sum(
            1
            for row in rows
            if row["metrics"]["peak_actual_pad_force_n"] > 25.0 or row["metrics"]["peak_total_actual_pad_force_n"] > 80.0
        ),
        "records": rows,
    }
    _write_json("phase2a_r1_pilot_results.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("diagnose", "settle", "nominal", "pilot"))
    args = parser.parse_args()
    if args.command == "diagnose":
        diagnose()
        return 0
    if args.command == "settle":
        return 0 if settle_test()["passed"] else 1
    if args.command == "nominal":
        return 0 if nominal()["passed"] else 1
    pilot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
