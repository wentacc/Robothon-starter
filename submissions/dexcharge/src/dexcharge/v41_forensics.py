from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import mujoco
import numpy as np

from . import hand_names, v40_names
from .bridge_sensors import socket_relative_metrics
from .config import PROJECT_ROOT
from .hand_sensors import (
    compliance_positions,
    compliance_velocities,
    fingertip_touches,
    frame_mat,
    frame_pos,
    id_for,
    stage_positions,
    stage_velocities,
    wrist_wrench,
)
from .v40_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    connector_swept_volume_sample,
    load_bridge_config,
    load_v40_config,
    read_jsonl,
    run_v40_episode,
    stable_hash,
    write_jsonl,
)
from .v40_interlock import combined_interlock_decision, interlock_features, pin_sensor_sample


FAILED_AXIS_CASES = (
    "y_neg",
    "y_pos",
    "z_neg",
    "z_pos",
    "roll_pos",
    "pitch_neg",
    "pitch_pos",
    "yaw_neg",
    "yaw_pos",
    "corner_yneg_zneg",
    "corner_yneg_zpos",
    "corner_ypos_zneg",
    "corner_ypos_zpos",
)
TRACE_CASES = ("nominal_0", "roll_neg", *FAILED_AXIS_CASES)
FAILURE_CLASSES = (
    "NO_STAGE_ADVANCE",
    "STAGE_MOVES_CONNECTOR_DOES_NOT",
    "GRIP_SLIP",
    "COMPLIANCE_ABSORPTION",
    "SOCKET_LEADIN_JAM",
    "SOCKET_WALL_JAM",
    "ANTI_ROTATION_RIB_JAM",
    "KEY_STRIP_OR_PIN_OBSTRUCTION",
    "INSUFFICIENT_X_ADVANCE",
    "SEAT_PIN_PLANE_MISSED_LATERAL",
    "SEAT_PIN_PLANE_MISSED_VERTICAL",
    "ORIENTATION_MISALIGNMENT_AT_SEAT_PLANE",
    "SUCCESS_BUT_RUNTIME_INTERLOCK_TOO_STRICT",
    "OTHER",
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _round_list(values: Iterable[float], digits: int = 8) -> list[float]:
    return [round(float(v), digits) for v in values]


def _site_socket_pos(model: mujoco.MjModel, data: mujoco.MjData, site: str) -> list[float] | None:
    try:
        socket_pos = frame_pos(model, data, "socket_frame")
        socket_mat = frame_mat(model, data, "socket_frame")
        return _round_list(socket_mat.T @ (frame_pos(model, data, site) - socket_pos))
    except KeyError:
        return None


def _connector_free_state(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    jid = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
    qadr = int(model.jnt_qposadr[jid])
    dadr = int(model.jnt_dofadr[jid])
    return {
        "qpos": _round_list(data.qpos[qadr : qadr + 7]),
        "qvel": _round_list(data.qvel[dadr : dadr + 6]),
    }


def _rel_pose(model: mujoco.MjModel, data: mujoco.MjData, frame_a: str, frame_b: str) -> tuple[np.ndarray, np.ndarray]:
    pos_a = frame_pos(model, data, frame_a)
    mat_a = frame_mat(model, data, frame_a)
    pos_b = frame_pos(model, data, frame_b)
    mat_b = frame_mat(model, data, frame_b)
    return mat_b.T @ (pos_a - pos_b), mat_b.T @ mat_a


def _category(g1: str, g2: str) -> str:
    names = {g1, g2}
    has_connector = any(name.startswith("connector_") for name in names)
    has_socket = any(name.startswith("socket_") for name in names)
    has_hand = any(name.startswith(("thumb_", "index_", "middle_", "ring_", "little_", "palm_")) for name in names)
    if any("floor" in name for name in names):
        return "floor_contact"
    if has_hand and has_socket:
        return "hand/finger collision with socket"
    if has_connector and any(name.startswith("seat_pin_") for name in names):
        return "connector vs seat pin"
    if has_connector and any(name.startswith(("key_strip_", "key_interlock_pin_")) for name in names):
        return "connector vs key strip"
    if not has_connector or not has_socket:
        return "no significant contact"
    if any("anti_rotation_rib" in name for name in names):
        return "key rail vs anti-rotation rib"
    if any("left_leadin" in name or "right_leadin" in name for name in names):
        return "connector nose vs left/right lead-in"
    if any("top_leadin" in name or "bottom_leadin" in name for name in names):
        return "connector nose vs top/bottom lead-in"
    if any("wall" in name or "seating_stop" in name for name in names):
        return "connector body vs wall"
    return "connector/socket other"


def _contact_rows(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    socket_pos = frame_pos(model, data, "socket_frame")
    socket_mat = frame_mat(model, data, "socket_frame")
    rows: list[dict[str, Any]] = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or f"geom_{contact.geom1}"
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or f"geom_{contact.geom2}"
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, index, force)
        point = np.array(contact.pos, dtype=float)
        normal = np.array(contact.frame[:3], dtype=float)
        socket_point = socket_mat.T @ (point - socket_pos)
        socket_normal = socket_mat.T @ normal
        category = _category(g1, g2)
        rows.append(
            {
                "geom1": g1,
                "geom2": g2,
                "category": category,
                "point_socket_frame": _round_list(socket_point),
                "normal_socket_frame": _round_list(socket_normal),
                "normal_force_n": round(abs(float(force[0])), 8),
                "dist_m": round(float(contact.dist), 8),
                "normal_opposes_insertion": bool(float(socket_normal[0]) < -0.15),
            }
        )
    rows.sort(key=lambda row: float(row["normal_force_n"]), reverse=True)
    return rows


def _contact_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, float | int]] = {}
    for row in rows:
        category = str(row["category"])
        force = float(row["normal_force_n"])
        item = by_category.setdefault(category, {"count": 0, "total_force_n": 0.0, "peak_force_n": 0.0})
        item["count"] = int(item["count"]) + 1
        item["total_force_n"] = float(item["total_force_n"]) + force
        item["peak_force_n"] = max(float(item["peak_force_n"]), force)
    for item in by_category.values():
        item["total_force_n"] = round(float(item["total_force_n"]), 8)
        item["peak_force_n"] = round(float(item["peak_force_n"]), 8)
    return by_category


class V41PhysicalTraceRecorder:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.rows: list[dict[str, Any]] = []
        self._contact_reference: dict[str, float] | None = None
        self._initial_connector_palm: tuple[np.ndarray, np.ndarray] | None = None

    def sample(self, model: mujoco.MjModel, data: mujoco.MjData, context: dict[str, Any]) -> None:
        case = str(context["case"])
        state = str(context["state"])
        pose = dict(context["pose_metrics"])
        stage = stage_positions(model, data)
        compliance = compliance_positions(model, data)
        connector_palm_pos, connector_palm_mat = _rel_pose(model, data, "connector_frame", "palm_frame")
        if self._initial_connector_palm is None and context.get("grasp_acquired"):
            self._initial_connector_palm = (connector_palm_pos.copy(), connector_palm_mat.copy())
        if self._initial_connector_palm is None:
            translation_drift = 0.0
            rotation_drift_deg = 0.0
        else:
            start_pos, start_mat = self._initial_connector_palm
            translation_drift = float(np.linalg.norm(connector_palm_pos - start_pos))
            delta_rot = start_mat.T @ connector_palm_mat
            trace = max(-1.0, min(3.0, float(np.trace(delta_rot))))
            rotation_drift_deg = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))

        contact_rows = _contact_rows(model, data)
        if self._contact_reference is None and (
            context.get("contact_confirmed")
            or any(str(row["category"]).startswith("connector") or str(row["category"]).startswith("key") for row in contact_rows)
        ):
            self._contact_reference = {
                "time_s": float(data.time),
                "stage_x": float(stage[0]),
                "compliance_x": float(compliance[0]),
                "depth_m": float(pose["insertion_depth_m"]),
            }
        if self._contact_reference is None:
            stage_delta_x = 0.0
            compliance_delta_x = 0.0
            connector_delta_x = 0.0
        else:
            stage_delta_x = float(stage[0]) - self._contact_reference["stage_x"]
            compliance_delta_x = float(compliance[0]) - self._contact_reference["compliance_x"]
            connector_delta_x = float(pose["insertion_depth_m"]) - self._contact_reference["depth_m"]

        pins = pin_sensor_sample(model, data)
        interlock = combined_interlock_decision(
            pins,
            depth_estimate_m=float(context.get("estimated_progress_m", 0.0)),
            grip_valid=int(context.get("active_fingers", 0)) >= 4,
            force_safe=True,
            config=self.config,
        )
        sweep = connector_swept_volume_sample(model, data)
        pin_sites = {
            channel: _site_socket_pos(model, data, f"seat_pin_{channel}_touch_site")
            for channel in v40_names.SEAT_PIN_CHANNELS
        }
        pin_sites["key"] = _site_socket_pos(model, data, "key_strip_touch_site")
        socket_pos = frame_pos(model, data, "socket_frame")
        socket_mat = frame_mat(model, data, "socket_frame")
        connector_center_socket, connector_rot_socket = _rel_pose(model, data, "connector_frame", "socket_frame")
        connector_tip_socket = socket_mat.T @ (frame_pos(model, data, "connector_tip") - socket_pos)
        audit = context.get("hand_contact_audit")
        wrist = wrist_wrench(model, data)
        row = {
            "case": case,
            "seed": int(context["seed"]),
            "controller": str(context["controller"]),
            "time_s": round(float(data.time), 6),
            "step": int(context["step"]),
            "controller_state": state,
            "stage_qpos": _round_list(stage),
            "stage_qvel": _round_list(stage_velocities(model, data)),
            "connector_free": _connector_free_state(model, data),
            "connector_pose_socket_frame": {
                "center": _round_list(connector_center_socket),
                "tip": _round_list(connector_tip_socket),
                "rotation_matrix": _round_list(connector_rot_socket.reshape(-1)),
            },
            "socket_pose_world": {
                "pos": _round_list(socket_pos),
                "rotation_matrix": _round_list(socket_mat.reshape(-1)),
            },
            "insertion_depth_m": float(pose["insertion_depth_m"]),
            "lateral_error_m": float(pose["lateral_error_m"]),
            "roll_error_deg": float(pose["roll_error_deg"]),
            "pitch_error_deg": float(pose["pitch_error_deg"]),
            "yaw_error_deg": float(pose["yaw_error_deg"]),
            "connector_actual_delta_x_since_contact_m": round(connector_delta_x, 8),
            "stage_delta_x_since_contact_m": round(stage_delta_x, 8),
            "compliance_delta_x_since_contact_m": round(compliance_delta_x, 8),
            "hand_connector_translation_drift_m": round(translation_drift, 8),
            "hand_connector_rotation_drift_deg": round(rotation_drift_deg, 8),
            "fingertip_touch": fingertip_touches(model, data),
            "fingertip_connector_contact_pairs": list(getattr(audit, "pad_connector_contact_pairs", ())) + list(getattr(audit, "palm_connector_contact_pairs", ())),
            "active_fingers": int(context.get("active_fingers", 0)),
            "wrist_force": _round_list(wrist["force"]),
            "wrist_torque": _round_list(wrist["torque"]),
            "compliance_qpos": _round_list(compliance),
            "compliance_qvel": _round_list(compliance_velocities(model, data)),
            "pin_sample": pins,
            "pin_features": interlock_features(pins),
            "combined_interlock": interlock,
            "contact_pairs": contact_rows,
            "contact_category_summary": _contact_summary(contact_rows),
            "connector_socket_contact_pairs": [row for row in contact_rows if row["category"].startswith("connector") or row["category"] == "key rail vs anti-rotation rib"],
            "connector_seat_pin_contact_pairs": [row for row in contact_rows if row["category"] == "connector vs seat pin"],
            "connector_key_strip_contact_pairs": [row for row in contact_rows if row["category"] == "connector vs key strip"],
            "pin_tip_socket_positions": pin_sites,
            "swept_volume": sweep,
        }
        self.rows.append(row)


def _compact_swept_volume(swept: dict[str, Any]) -> dict[str, Any]:
    surfaces = {}
    for name, surface in (swept.get("surfaces") or {}).items():
        surfaces[name] = {
            "socket_local_min": surface.get("socket_local_min"),
            "socket_local_max": surface.get("socket_local_max"),
        }
    return {
        "connector_frame_socket_local": swept.get("connector_frame_socket_local"),
        "surfaces": surfaces,
    }


def _compact_interlock(decision: dict[str, Any]) -> dict[str, Any]:
    return {
        "valid": bool(decision.get("valid")),
        "status": decision.get("status"),
        "four_seat_valid": bool(decision.get("four_seat_valid")),
        "key_valid": bool(decision.get("key_valid")),
        "depth_valid": bool(decision.get("depth_valid")),
        "velocity_low": bool(decision.get("velocity_low")),
        "features": decision.get("features", {}),
        "predicates": decision.get("predicates", {}),
        "residuals": decision.get("residuals", {}),
    }


def _compact_trace_row(row: dict[str, Any]) -> dict[str, Any]:
    source_contacts = row.get("contact_pairs", [])
    compact_contacts = [
        {
            "geom1": item.get("geom1"),
            "geom2": item.get("geom2"),
            "category": item.get("category"),
            "point_socket_frame": item.get("point_socket_frame"),
            "normal_socket_frame": item.get("normal_socket_frame"),
            "normal_force_n": item.get("normal_force_n"),
            "dist_m": item.get("dist_m"),
            "normal_opposes_insertion": item.get("normal_opposes_insertion"),
        }
        for item in source_contacts[:4]
    ]
    return {
        "case": row.get("case"),
        "seed": row.get("seed"),
        "controller": row.get("controller"),
        "time_s": row.get("time_s"),
        "step": row.get("step"),
        "controller_state": row.get("controller_state"),
        "stage_qpos": row.get("stage_qpos"),
        "stage_qvel": row.get("stage_qvel"),
        "connector_free": row.get("connector_free"),
        "connector_pose_socket_frame": row.get("connector_pose_socket_frame"),
        "socket_pose_world": row.get("socket_pose_world"),
        "insertion_depth_m": row.get("insertion_depth_m"),
        "lateral_error_m": row.get("lateral_error_m"),
        "roll_error_deg": row.get("roll_error_deg"),
        "pitch_error_deg": row.get("pitch_error_deg"),
        "yaw_error_deg": row.get("yaw_error_deg"),
        "connector_actual_delta_x_since_contact_m": row.get("connector_actual_delta_x_since_contact_m"),
        "stage_delta_x_since_contact_m": row.get("stage_delta_x_since_contact_m"),
        "compliance_delta_x_since_contact_m": row.get("compliance_delta_x_since_contact_m"),
        "hand_connector_translation_drift_m": row.get("hand_connector_translation_drift_m"),
        "hand_connector_rotation_drift_deg": row.get("hand_connector_rotation_drift_deg"),
        "fingertip_touch": row.get("fingertip_touch"),
        "fingertip_connector_contact_pairs": row.get("fingertip_connector_contact_pairs"),
        "active_fingers": row.get("active_fingers"),
        "wrist_force": row.get("wrist_force"),
        "wrist_torque": row.get("wrist_torque"),
        "compliance_qpos": row.get("compliance_qpos"),
        "compliance_qvel": row.get("compliance_qvel"),
        "pin_sample": row.get("pin_sample"),
        "pin_features": row.get("pin_features"),
        "combined_interlock": _compact_interlock(row.get("combined_interlock", {})),
        "contact_pairs": compact_contacts,
        "contact_pair_count": len(source_contacts),
        "contact_pairs_truncated": len(source_contacts) > len(compact_contacts),
        "contact_category_summary": row.get("contact_category_summary"),
        "connector_seat_pin_contact_pairs": [item for item in compact_contacts if item.get("category") == "connector vs seat pin"],
        "connector_key_strip_contact_pairs": [item for item in compact_contacts if item.get("category") == "connector vs key strip"],
        "pin_tip_socket_positions": row.get("pin_tip_socket_positions"),
        "swept_volume": _compact_swept_volume(row.get("swept_volume", {})),
        "episode_success": row.get("episode_success"),
        "episode_failure_reason": row.get("episode_failure_reason"),
    }


def run_reproduction() -> dict[str, Any]:
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    axis = _load(EVIDENCE_DIR / "v40b_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    validation = _load(EVIDENCE_DIR / "v40b_validation.json")
    payload = {
        "status": "PASS" if nominal.get("status") == "PASS" and int(axis.get("axis_successes", -1)) == 4 else "FAIL",
        "nominal_open_loop": nominal.get("open_loop_successes", 0),
        "nominal_ablation": nominal.get("ablation_successes", 0),
        "nominal_tactile": nominal.get("tactile_successes", 0),
        "axis_tactile": axis.get("axis_successes", 0),
        "failed_cases": axis.get("failed_cases", []),
        "false_seat_claims": axis.get("false_seat_claims", 0),
        "drops": axis.get("drops", 0),
        "force_violations": axis.get("force_violations", 0),
        "combined_interlock_calibration": (_load(EVIDENCE_DIR / "v40_combined_interlock_validation.json") or {}).get("status"),
        "runtime_physical_interlock": "PASS" if (_load(EVIDENCE_DIR / "v40_combined_interlock_validation.json") or {}).get("status") == "PASS" else "FAIL",
        "strict_x_acceptance": axis.get("strict_x_acceptance"),
        "rollback": axis.get("x_rollback"),
        "accepted_x_seat_regressions": axis.get("accepted_x_seat_regressions", 0),
        "v40b_validation_status": validation.get("status"),
        "v40b_validation_failure": validation.get("failure"),
    }
    _write_json(EVIDENCE_DIR / "v41_v40b_reproduction.json", payload)
    return payload


def run_physical_trace() -> dict[str, Any]:
    config = load_v40_config()
    bridge = load_bridge_config()
    cases = {name: perturbation for name, perturbation in axis_cases(config)}
    trace_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for name in TRACE_CASES:
        perturbation = cases[name]
        recorder = V41PhysicalTraceRecorder(config)
        row = run_v40_episode(
            seed=perturbation.seed,
            controller=v40_names.TACTILE_PROBE,
            config=config,
            bridge_config=bridge,
            perturbation=perturbation,
            case=name,
            diagnostic_recorder=recorder,
        )
        for trace in recorder.rows:
            trace["episode_success"] = bool(row.get("success"))
            trace["episode_failure_reason"] = row.get("failure_reason")
        trace_rows.extend(_compact_trace_row(trace) for trace in recorder.rows)
        summaries.append(
            {
                "case": name,
                "success": bool(row.get("success")),
                "failure_reason": row.get("failure_reason"),
                "trace_rows": len(recorder.rows),
                "completion_time_s": row.get("completion_time_s"),
                "terminal_state": row.get("metrics", {}).get("controller_terminal_state"),
            }
        )
    write_jsonl(OUTPUT_DIR / "v41_physical_trace.jsonl", trace_rows)
    payload = {
        "status": "PASS" if len(trace_rows) > 0 and all(item["trace_rows"] > 0 for item in summaries) else "FAIL",
        "selected_cases": list(TRACE_CASES),
        "case_summaries": summaries,
        "trace_rows": len(trace_rows),
        "sample_rate_hz": "control_dt",
        "trace_hash": stable_hash([{k: row.get(k) for k in ("case", "time_s", "controller_state", "insertion_depth_m")} for row in trace_rows]),
    }
    _write_json(EVIDENCE_DIR / "v41_physical_trace_summary.json", payload)
    return payload


def _rows_by_case() -> dict[str, list[dict[str, Any]]]:
    rows = read_jsonl(OUTPUT_DIR / "v41_physical_trace.jsonl")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case"])].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: float(row["time_s"]))
    return grouped


def _snapshot(row: dict[str, Any] | None, event: str, present: bool = True) -> dict[str, Any]:
    if row is None:
        return {"event": event, "present": False}
    contacts = sorted(row.get("contact_pairs", []), key=lambda item: float(item.get("normal_force_n", 0.0)), reverse=True)[:10]
    return {
        "event": event,
        "present": present,
        "time_s": row.get("time_s"),
        "controller_state": row.get("controller_state"),
        "connector_pose_socket_frame": row.get("connector_pose_socket_frame"),
        "stage_qpos": row.get("stage_qpos"),
        "connector_actual_depth_m": row.get("insertion_depth_m"),
        "lateral_error_m": row.get("lateral_error_m"),
        "roll_error_deg": row.get("roll_error_deg"),
        "pitch_error_deg": row.get("pitch_error_deg"),
        "yaw_error_deg": row.get("yaw_error_deg"),
        "pin_features": row.get("pin_features"),
        "combined_interlock": row.get("combined_interlock"),
        "hand_connector_translation_drift_m": row.get("hand_connector_translation_drift_m"),
        "top_contact_pairs": contacts,
        "contact_category_summary": row.get("contact_category_summary"),
    }


def run_event_snapshots() -> dict[str, Any]:
    grouped = _rows_by_case()
    snapshots: dict[str, Any] = {}
    for case in FAILED_AXIS_CASES:
        rows = grouped.get(case, [])
        if not rows:
            snapshots[case] = {"status": "FAIL", "snapshots": {}}
            continue
        def first(pred):
            return next((row for row in rows if pred(row)), None)
        def max_by(key):
            return max(rows, key=lambda row: float(row.get(key, 0.0) or 0.0))
        def max_feature(name):
            return max(rows, key=lambda row: float((row.get("pin_features") or {}).get(name, 0.0) or 0.0))
        case_snaps = {
            "contact_confirmed": _snapshot(first(lambda r: r["controller_state"] == "CONTACT_CONFIRM" or bool(r.get("connector_socket_contact_pairs"))), "contact_confirmed"),
            "first_probe_start": _snapshot(first(lambda r: "PROBE" in str(r["controller_state"]) or "TERMINAL_INTERLOCK" in str(r["controller_state"])), "first_probe_start"),
            "first_accepted_candidate_or_rollback": _snapshot(first(lambda r: "ROLLBACK" in str(r["controller_state"]) or "APPLY" in str(r["controller_state"])), "first_accepted_candidate_or_rollback"),
            "first_progressive_x_advance_start": _snapshot(first(lambda r: "X_RESEAT" in str(r["controller_state"]) or "PROGRESSIVE" in str(r["controller_state"])), "first_progressive_x_advance_start"),
            "maximum_achieved_stage_x": _snapshot(max_by("stage_delta_x_since_contact_m"), "maximum_achieved_stage_x"),
            "maximum_connector_actual_depth": _snapshot(max_by("insertion_depth_m"), "maximum_connector_actual_depth"),
            "maximum_seat_pin_compression": _snapshot(max_feature("min_seat_compression"), "maximum_seat_pin_compression"),
            "maximum_key_strip_signal": _snapshot(max_feature("key_interlock_margin"), "maximum_key_strip_signal"),
            "terminal_state": _snapshot(first(lambda r: r["controller_state"] in v40_names.TERMINAL_STATES) or rows[-1], "terminal_state"),
            "final_timestep": _snapshot(rows[-1], "final_timestep"),
        }
        snapshots[case] = {"status": "PASS", "snapshots": case_snaps}
    payload = {
        "status": "PASS" if all(item.get("status") == "PASS" for item in snapshots.values()) else "FAIL",
        "failed_cases": list(FAILED_AXIS_CASES),
        "snapshots": snapshots,
    }
    _write_json(EVIDENCE_DIR / "v41_failure_snapshots.json", payload)
    return payload


def _dominant_contact(rows: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    best_category = "no significant contact"
    best_force = 0.0
    first_blocking: dict[str, Any] | None = None
    impulse = Counter()
    peaks: dict[str, float] = defaultdict(float)
    for row in rows:
        for contact in row.get("contact_pairs", []):
            category = str(contact["category"])
            force = float(contact.get("normal_force_n", 0.0) or 0.0)
            impulse[category] += force
            peaks[category] = max(peaks[category], force)
            if force > best_force:
                best_force = force
                best_category = category
            if first_blocking is None and force >= 0.05 and category not in {"no significant contact", "connector vs seat pin", "connector vs key strip"}:
                first_blocking = {"time_s": row["time_s"], "category": category, "contact": contact}
    return best_category, {
        "first_blocking_contact": first_blocking or {"time_s": None, "category": "no significant contact"},
        "max_force_category": best_category,
        "max_force_n": round(best_force, 8),
        "force_impulse_by_category": {k: round(float(v), 8) for k, v in sorted(impulse.items())},
        "peak_force_by_category": {k: round(float(v), 8) for k, v in sorted(peaks.items())},
    }


def _classify_case(rows: list[dict[str, Any]], basin: dict[str, Any]) -> tuple[str, str, float, str]:
    max_stage = max(float(row.get("stage_delta_x_since_contact_m", 0.0) or 0.0) for row in rows)
    max_connector = max(float(row.get("connector_actual_delta_x_since_contact_m", 0.0) or 0.0) for row in rows)
    max_depth = max(float(row.get("insertion_depth_m", 0.0) or 0.0) for row in rows)
    max_slip = max(float(row.get("hand_connector_translation_drift_m", 0.0) or 0.0) for row in rows)
    max_compliance = max(abs(float(row.get("compliance_delta_x_since_contact_m", 0.0) or 0.0)) for row in rows)
    final = rows[-1]
    category = basin.get("max_force_category", "no significant contact")
    max_min_seat = max(float((row.get("pin_features") or {}).get("min_seat_compression", 0.0) or 0.0) for row in rows)
    seat_pin_contact = any(row.get("connector_seat_pin_contact_pairs") for row in rows)
    if max_stage < 0.00025:
        return "NO_STAGE_ADVANCE", "INSUFFICIENT_X_ADVANCE", 0.80, f"max stage delta {max_stage:.4f} m"
    if max_stage >= 0.0005 and max_connector < 0.0002:
        return "STAGE_MOVES_CONNECTOR_DOES_NOT", "GRIP_SLIP" if max_slip > 0.002 else "COMPLIANCE_ABSORPTION", 0.75, f"stage {max_stage:.4f} m, connector {max_connector:.4f} m"
    if max_slip > 0.004:
        return "GRIP_SLIP", "STAGE_MOVES_CONNECTOR_DOES_NOT", 0.72, f"hand/connector drift {max_slip:.4f} m"
    if "lead-in" in category:
        return "SOCKET_LEADIN_JAM", "INSUFFICIENT_X_ADVANCE", 0.70, f"dominant contact {category}"
    if "wall" in category:
        return "SOCKET_WALL_JAM", "INSUFFICIENT_X_ADVANCE", 0.70, f"dominant contact {category}"
    if "anti-rotation" in category:
        return "ANTI_ROTATION_RIB_JAM", "ORIENTATION_MISALIGNMENT_AT_SEAT_PLANE", 0.70, f"dominant contact {category}"
    if category in {"connector vs seat pin", "connector vs key strip"} and max_depth < 0.030:
        return "KEY_STRIP_OR_PIN_OBSTRUCTION", "INSUFFICIENT_X_ADVANCE", 0.65, f"pin/key contact before seat plane, depth {max_depth:.4f} m"
    if max_depth < 0.030:
        if max_compliance > max_connector + 0.001:
            return "COMPLIANCE_ABSORPTION", "INSUFFICIENT_X_ADVANCE", 0.62, f"depth {max_depth:.4f} m, compliance delta {max_compliance:.4f} m"
        return "INSUFFICIENT_X_ADVANCE", "SOCKET_LEADIN_JAM" if "lead-in" in category else "OTHER", 0.68, f"max depth {max_depth:.4f} m"
    if max_min_seat < 0.12:
        lateral = abs(float(final.get("lateral_error_m", 0.0) or 0.0))
        if lateral > 0.0025:
            return "SEAT_PIN_PLANE_MISSED_LATERAL", "ORIENTATION_MISALIGNMENT_AT_SEAT_PLANE", 0.68, f"seat plane reached but min seat {max_min_seat:.3f}, lateral {lateral:.4f} m"
        return "ORIENTATION_MISALIGNMENT_AT_SEAT_PLANE", "SEAT_PIN_PLANE_MISSED_LATERAL", 0.66, f"seat plane reached but min seat {max_min_seat:.3f}"
    if seat_pin_contact and not bool(final.get("combined_interlock", {}).get("valid")):
        return "ORIENTATION_MISALIGNMENT_AT_SEAT_PLANE", "SUCCESS_BUT_RUNTIME_INTERLOCK_TOO_STRICT", 0.60, f"seat pin contact exists but final interlock invalid"
    return "OTHER", "INSUFFICIENT_X_ADVANCE", 0.45, "mixed mechanism"


def run_contact_basin_analysis() -> dict[str, Any]:
    grouped = _rows_by_case()
    cases: dict[str, Any] = {}
    for case in FAILED_AXIS_CASES:
        rows = grouped.get(case, [])
        category, summary = _dominant_contact(rows)
        first = summary["first_blocking_contact"]
        contact = first.get("contact") if isinstance(first, dict) else None
        cases[case] = {
            "first_blocking_contact_time_s": first.get("time_s") if isinstance(first, dict) else None,
            "first_blocking_contact_category": first.get("category") if isinstance(first, dict) else "no significant contact",
            "max_force_category": category,
            "force_impulse_by_category": summary["force_impulse_by_category"],
            "peak_force_by_category": summary["peak_force_by_category"],
            "normal_opposed_insertion": bool(contact.get("normal_opposes_insertion")) if isinstance(contact, dict) else False,
            "normal_pushes_toward_missing_pins": "unknown",
        }
    payload = {"status": "PASS" if len(cases) == len(FAILED_AXIS_CASES) else "FAIL", "cases": cases}
    _write_json(EVIDENCE_DIR / "v41_contact_basin_analysis.json", payload)
    return payload


def run_transmission_analysis() -> dict[str, Any]:
    grouped = _rows_by_case()
    basin = _load(EVIDENCE_DIR / "v41_contact_basin_analysis.json").get("cases", {})
    cases: dict[str, Any] = {}
    for case in FAILED_AXIS_CASES:
        rows = grouped.get(case, [])
        if not rows:
            continue
        max_stage = max(float(row.get("stage_delta_x_since_contact_m", 0.0) or 0.0) for row in rows)
        max_connector = max(float(row.get("connector_actual_delta_x_since_contact_m", 0.0) or 0.0) for row in rows)
        max_depth = max(float(row.get("insertion_depth_m", 0.0) or 0.0) for row in rows)
        max_slip = max(float(row.get("hand_connector_translation_drift_m", 0.0) or 0.0) for row in rows)
        max_compliance = max(abs(float(row.get("compliance_delta_x_since_contact_m", 0.0) or 0.0)) for row in rows)
        seat_plane_reached = max_depth >= 0.030
        pin_plane_reached = any(row.get("connector_seat_pin_contact_pairs") for row in rows) or max(float((row.get("pin_features") or {}).get("min_seat_compression", 0.0) or 0.0) for row in rows) > 0.0
        key_plane_reached = any(row.get("connector_key_strip_contact_pairs") for row in rows) or max(float((row.get("pin_features") or {}).get("key_interlock_margin", 0.0) or 0.0) for row in rows) > 0.02
        primary, secondary, confidence, evidence = _classify_case(rows, basin.get(case, {}))
        cases[case] = {
            "stage_to_connector_x_gain": round(max_connector / max_stage, 6) if abs(max_stage) > 1e-9 else 0.0,
            "max_stage_delta_x_m": round(max_stage, 8),
            "max_connector_actual_delta_x_m": round(max_connector, 8),
            "grip_slip_m": round(max_slip, 8),
            "compliance_absorption_m": round(max(0.0, max_stage - max_connector - max_slip), 8),
            "max_compliance_delta_x_m": round(max_compliance, 8),
            "max_connector_depth_m": round(max_depth, 8),
            "seat_plane_reached": bool(seat_plane_reached),
            "pin_plane_reached": bool(pin_plane_reached),
            "key_plane_reached": bool(key_plane_reached),
            "primary_class": primary,
            "secondary_class": secondary,
            "confidence": confidence,
            "classification_evidence": evidence,
        }
    payload = {"status": "PASS" if len(cases) == len(FAILED_AXIS_CASES) else "FAIL", "cases": cases}
    _write_json(EVIDENCE_DIR / "v41_transmission_analysis.json", payload)
    return payload


def _surface_points(row: dict[str, Any]) -> list[np.ndarray]:
    points: list[np.ndarray] = []
    for surface in (row.get("swept_volume", {}).get("surfaces") or {}).values():
        corners = surface.get("socket_local_corners")
        if corners:
            for point in corners:
                points.append(np.array(point, dtype=float))
            continue
        mn = surface.get("socket_local_min")
        mx = surface.get("socket_local_max")
        if mn is None or mx is None:
            continue
        for x in (float(mn[0]), float(mx[0])):
            for y in (float(mn[1]), float(mx[1])):
                for z in (float(mn[2]), float(mx[2])):
                    points.append(np.array([x, y, z], dtype=float))
    return points


def run_pin_distance_analysis() -> dict[str, Any]:
    grouped = _rows_by_case()
    cases: dict[str, Any] = {}
    for case in FAILED_AXIS_CASES:
        rows = grouped.get(case, [])
        if not rows:
            continue
        max_depth_row = max(rows, key=lambda row: float(row.get("insertion_depth_m", 0.0) or 0.0))
        points = _surface_points(max_depth_row)
        pin_distances: dict[str, Any] = {}
        for name, pos in (max_depth_row.get("pin_tip_socket_positions") or {}).items():
            if pos is None or not points:
                pin_distances[name] = {"min_distance_m": None}
                continue
            pin = np.array(pos, dtype=float)
            deltas = [point - pin for point in points]
            distances = [float(np.linalg.norm(delta)) for delta in deltas]
            nearest = deltas[int(np.argmin(distances))]
            pin_distances[name] = {
                "tip_socket_position": _round_list(pin),
                "min_distance_m": round(min(distances), 8),
                "nearest_surface_delta_m": _round_list(nearest),
                "additional_x_to_nearest_surface_m": round(max(0.0, float(nearest[0])), 8),
            }
        seat_dist = [value.get("min_distance_m") for key, value in pin_distances.items() if key != "key" and value.get("min_distance_m") is not None]
        required_y = 0.0
        required_z = 0.0
        if pin_distances.get("upper_left", {}).get("nearest_surface_delta_m") and pin_distances.get("lower_right", {}).get("nearest_surface_delta_m"):
            deltas = [value["nearest_surface_delta_m"] for key, value in pin_distances.items() if key != "key" and value.get("nearest_surface_delta_m")]
            required_y = float(np.median([delta[1] for delta in deltas]))
            required_z = float(np.median([delta[2] for delta in deltas]))
        cases[case] = {
            "max_depth_time_s": max_depth_row.get("time_s"),
            "max_depth_m": max_depth_row.get("insertion_depth_m"),
            "pin_distances": pin_distances,
            "small_additional_x_could_contact_pins": bool(seat_dist and min(seat_dist) <= 0.003),
            "required_correction_evaluator_only": {
                "y_m": round(required_y, 8),
                "z_m": round(required_z, 8),
                "roll_pitch_yaw": "requires contact-normal fit; not passed to runtime",
            },
        }
    payload = {"status": "PASS" if len(cases) == len(FAILED_AXIS_CASES) else "FAIL", "cases": cases}
    _write_json(EVIDENCE_DIR / "v41_pin_distance_analysis.json", payload)
    return payload


def run_failure_taxonomy() -> dict[str, Any]:
    transmission = _load(EVIDENCE_DIR / "v41_transmission_analysis.json").get("cases", {})
    contact = _load(EVIDENCE_DIR / "v41_contact_basin_analysis.json").get("cases", {})
    pin = _load(EVIDENCE_DIR / "v41_pin_distance_analysis.json").get("cases", {})
    cases: dict[str, Any] = {}
    counts = Counter()
    recommendations = Counter()
    for case in FAILED_AXIS_CASES:
        tx = transmission.get(case, {})
        primary = str(tx.get("primary_class", "OTHER"))
        secondary = str(tx.get("secondary_class", "OTHER"))
        counts[primary] += 1
        if primary in {"STAGE_MOVES_CONNECTOR_DOES_NOT", "GRIP_SLIP"}:
            rec = "REPAIR_GRIP_TRANSMISSION"
        elif primary == "COMPLIANCE_ABSORPTION":
            rec = "REPAIR_COMPLIANCE_OR_X_PATH"
        elif primary in {"SOCKET_LEADIN_JAM", "SOCKET_WALL_JAM", "ANTI_ROTATION_RIB_JAM", "INSUFFICIENT_X_ADVANCE"}:
            rec = "REPAIR_APPROACH_SEARCH"
        elif primary in {"SEAT_PIN_PLANE_MISSED_LATERAL", "SEAT_PIN_PLANE_MISSED_VERTICAL"}:
            rec = "REPAIR_PIN_GEOMETRY"
        elif primary in {"ORIENTATION_MISALIGNMENT_AT_SEAT_PLANE"}:
            rec = "REPAIR_TERMINAL_CONTROLLER"
        elif primary == "SUCCESS_BUT_RUNTIME_INTERLOCK_TOO_STRICT":
            rec = "RELAX_OR_RECALIBRATE_INTERLOCK"
        else:
            rec = "STOP_GATE_R_DEEP_TUNING"
        recommendations[rec] += 1
        cases[case] = {
            "primary_class": primary,
            "secondary_class": secondary,
            "confidence": tx.get("confidence", 0.0),
            "evidence": {
                "transmission": tx,
                "contact": contact.get(case, {}),
                "pin_distance": pin.get(case, {}),
            },
            "recommended_next_fix": rec,
        }
    dominant = counts.most_common(1)[0][0] if counts else "OTHER"
    recommended = recommendations.most_common(1)[0][0] if recommendations else "STOP_GATE_R_DEEP_TUNING"
    payload = {
        "status": "PASS" if len(cases) == len(FAILED_AXIS_CASES) else "FAIL",
        "dominant_failure_class": dominant,
        "failure_class_counts": {name: int(counts.get(name, 0)) for name in FAILURE_CLASSES},
        "recommended_next_fix": recommended,
        "cases": cases,
    }
    _write_json(EVIDENCE_DIR / "v41_failure_taxonomy.json", payload)
    return payload


def run_analyze() -> dict[str, Any]:
    snapshots = run_event_snapshots()
    contact = run_contact_basin_analysis()
    transmission = run_transmission_analysis()
    pin = run_pin_distance_analysis()
    taxonomy = run_failure_taxonomy()
    payload = {
        "status": "PASS" if all(piece.get("status") == "PASS" for piece in (snapshots, contact, transmission, pin, taxonomy)) else "FAIL",
        "event_snapshots_complete": snapshots.get("status"),
        "transmission_analysis": transmission.get("status"),
        "contact_basin_analysis": contact.get("status"),
        "pin_distance_analysis": pin.get("status"),
        "dominant_failure_class": taxonomy.get("dominant_failure_class"),
        "recommended_next_fix": taxonomy.get("recommended_next_fix"),
    }
    _write_json(EVIDENCE_DIR / "v41_analysis_summary.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["reproduction", "physical-trace", "analyze", "all"])
    args = parser.parse_args(argv)
    if args.command == "reproduction":
        payload = run_reproduction()
    elif args.command == "physical-trace":
        payload = run_physical_trace()
    elif args.command == "analyze":
        payload = run_analyze()
    else:
        pieces = [run_reproduction(), run_physical_trace(), run_analyze()]
        payload = {"status": "PASS" if all(piece.get("status") == "PASS" for piece in pieces) else "FAIL"}
        _write_json(EVIDENCE_DIR / "v41_all.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
