from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import hand_names, v40_names
from .bridge_episode import BridgeSocketPerturbation, connector_randomization_from_bridge
from .bridge_grasp_adapter import Phase2AGraspHandoffAdapter
from .bridge_sensors import bridge_contact_summary, connector_socket_contacts, socket_relative_metrics
from .config import PROJECT_ROOT
from .grasp_episode import initialize_episode_state, load_hand_config
from .hand_sensors import (
    actuator_forces,
    compliance_positions,
    compliance_velocities,
    contact_audit,
    finite_state,
    fingertip_touches,
    frame_mat,
    frame_pos,
    palm_touch,
    sensor_values,
    stage_positions,
    stage_velocities,
    wrist_wrench,
)
from .v40_controller import (
    V40OpenLoopInsertionBaseline,
    V40PhysicalProbeController,
    V40SensorBlindProbeAblation,
)
from .v40_interlock import combined_interlock_decision, interlock_features, normalized_compression, pin_sensor_sample
from .v40_contact_audit import contact_audit_v32
from .v40_model import load_v40_model, model_hash
from .v40_observation import V40Observation


CONFIG_PATH = PROJECT_ROOT / "configs" / "v40_progressive_x_seat_advance.json"
BRIDGE_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2b_bridge.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"


CONTROLLER_TYPES = {
    v40_names.OPEN_LOOP: V40OpenLoopInsertionBaseline,
    v40_names.SENSOR_BLIND_ABLATION: V40SensorBlindProbeAblation,
    v40_names.TACTILE_PROBE: V40PhysicalProbeController,
}


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_v40_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_bridge_config() -> dict[str, Any]:
    return json.loads(BRIDGE_CONFIG_PATH.read_text(encoding="utf-8"))


def axis_cases(config: dict[str, Any]) -> list[tuple[str, BridgeSocketPerturbation]]:
    axis = config["axis_cases"]
    yz = float(axis["corner_yz_m"])
    return [
        ("nominal_0", BridgeSocketPerturbation(seed=3001)),
        ("nominal_1", BridgeSocketPerturbation(seed=3002)),
        ("nominal_2", BridgeSocketPerturbation(seed=3003)),
        ("y_neg", BridgeSocketPerturbation(seed=4601, socket_y_m=float(axis["y_m"][0]))),
        ("y_pos", BridgeSocketPerturbation(seed=4602, socket_y_m=float(axis["y_m"][1]))),
        ("z_neg", BridgeSocketPerturbation(seed=4603, socket_z_m=float(axis["z_m"][0]))),
        ("z_pos", BridgeSocketPerturbation(seed=4604, socket_z_m=float(axis["z_m"][1]))),
        ("roll_neg", BridgeSocketPerturbation(seed=4605, socket_roll_deg=float(axis["roll_deg"][0]))),
        ("roll_pos", BridgeSocketPerturbation(seed=4606, socket_roll_deg=float(axis["roll_deg"][1]))),
        ("pitch_neg", BridgeSocketPerturbation(seed=4607, socket_pitch_deg=float(axis["pitch_deg"][0]))),
        ("pitch_pos", BridgeSocketPerturbation(seed=4608, socket_pitch_deg=float(axis["pitch_deg"][1]))),
        ("yaw_neg", BridgeSocketPerturbation(seed=4609, socket_yaw_deg=float(axis["yaw_deg"][0]))),
        ("yaw_pos", BridgeSocketPerturbation(seed=4610, socket_yaw_deg=float(axis["yaw_deg"][1]))),
        ("corner_yneg_zneg", BridgeSocketPerturbation(seed=4611, socket_y_m=-yz, socket_z_m=-yz)),
        ("corner_yneg_zpos", BridgeSocketPerturbation(seed=4612, socket_y_m=-yz, socket_z_m=yz)),
        ("corner_ypos_zneg", BridgeSocketPerturbation(seed=4613, socket_y_m=yz, socket_z_m=-yz)),
        ("corner_ypos_zpos", BridgeSocketPerturbation(seed=4614, socket_y_m=yz, socket_z_m=yz)),
    ]


def randomized_perturbation(seed: int, config: dict[str, Any]) -> BridgeSocketPerturbation:
    rng = np.random.default_rng(seed)
    pickup = config["pickup_randomization"]
    socket = config["socket_randomization"]
    return BridgeSocketPerturbation(
        seed=seed,
        socket_y_m=float(rng.uniform(*socket["y_m"])),
        socket_z_m=float(rng.uniform(*socket["z_m"])),
        socket_roll_deg=float(rng.uniform(*socket["roll_deg"])),
        socket_pitch_deg=float(rng.uniform(*socket["pitch_deg"])),
        socket_yaw_deg=float(rng.uniform(*socket["yaw_deg"])),
        connector_x_m=float(rng.uniform(*pickup["connector_x_m"])),
        connector_y_m=float(rng.uniform(*pickup["connector_y_m"])),
        connector_yaw_deg=float(rng.uniform(*pickup["connector_yaw_deg"])),
    )


def nose_touches(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    values: dict[str, float] = {}
    for channel in v40_names.NOSE_CHANNELS:
        name = f"nose_touch_{channel}"
        try:
            values[channel] = float(sensor_values(model, data, name)[0])
        except KeyError:
            values[channel] = 0.0
    return values


def seat_touches(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    values: dict[str, float] = {}
    for channel in v40_names.SEAT_CHANNELS:
        name = f"seat_touch_{channel}"
        try:
            values[channel] = float(sensor_values(model, data, name)[0])
        except KeyError:
            values[channel] = 0.0
    return values


def pin_sensors(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, dict[str, float]]:
    return pin_sensor_sample(model, data)


def connector_local_contact_cloud(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    contacts = connector_socket_contacts(model, data)
    connector_pos = frame_pos(model, data, "connector_frame")
    connector_mat = frame_mat(model, data, "connector_frame")
    socket_pos = frame_pos(model, data, "socket_frame")
    socket_mat = frame_mat(model, data, "socket_frame")
    rows: list[dict[str, Any]] = []
    for pair in contacts["pairs"]:
        point = np.array(pair.get("point", [0.0, 0.0, 0.0]), dtype=float)
        normal = np.array(pair.get("normal", [0.0, 0.0, 0.0]), dtype=float)
        rows.append(
            {
                **pair,
                "connector_local_point": [round(float(v), 8) for v in connector_mat.T @ (point - connector_pos)],
                "connector_local_normal": [round(float(v), 8) for v in connector_mat.T @ normal],
                "socket_local_point": [round(float(v), 8) for v in socket_mat.T @ (point - socket_pos)],
                "socket_local_normal": [round(float(v), 8) for v in socket_mat.T @ normal],
            }
        )
    return {
        "contact_count": contacts["contact_count"],
        "total_force_n": contacts["total_force_n"],
        "peak_force_n": contacts["peak_force_n"],
        "pairs": rows,
    }


CONNECTOR_SWEEP_BOXES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "nose": ((0.035, 0.0, 0.0), (0.014, 0.0062, 0.0062)),
    "body": ((0.015, 0.0, 0.0), (0.014, 0.0090, 0.0090)),
    "shoulder": ((-0.001, 0.0, 0.0), (0.006, 0.0135, 0.0135)),
    "key_rail": ((0.033, 0.0048, 0.0088), (0.014, 0.0016, 0.0026)),
}


def _box_corners(center: tuple[float, float, float], half_size: tuple[float, float, float]) -> np.ndarray:
    cx, cy, cz = center
    hx, hy, hz = half_size
    return np.array(
        [[cx + sx * hx, cy + sy * hy, cz + sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=float,
    )


def connector_swept_volume_sample(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    """Evaluator-only geometry log used offline for gauge-pin synthesis."""
    connector_pos = frame_pos(model, data, "connector_frame")
    connector_mat = frame_mat(model, data, "connector_frame")
    socket_pos = frame_pos(model, data, "socket_frame")
    socket_mat = frame_mat(model, data, "socket_frame")
    surfaces: dict[str, Any] = {}
    for name, (center, half_size) in CONNECTOR_SWEEP_BOXES.items():
        local = _box_corners(center, half_size)
        world = (connector_mat @ local.T).T + connector_pos
        socket_local = (socket_mat.T @ (world - socket_pos).T).T
        surfaces[name] = {
            "connector_local_corners": [[round(float(v), 8) for v in row] for row in local],
            "socket_local_corners": [[round(float(v), 8) for v in row] for row in socket_local],
            "socket_local_min": [round(float(v), 8) for v in np.min(socket_local, axis=0)],
            "socket_local_max": [round(float(v), 8) for v in np.max(socket_local, axis=0)],
        }
    return {
        "connector_frame_socket_local": [round(float(v), 8) for v in socket_mat.T @ (connector_pos - socket_pos)],
        "surfaces": surfaces,
    }


def make_v40_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    state_name: str,
    command_history_len: int,
    bridge_config: dict[str, Any],
    contact_reference_x: tuple[float, float] | None = None,
) -> V40Observation:
    wrench = wrist_wrench(model, data)
    act = actuator_forces(model, data)
    finger_forces = tuple(float(act[f"act_{joint}"]) for joint in hand_names.FINGER_JOINTS)
    stage = stage_positions(model, data)
    compliance = compliance_positions(model, data)
    pins = pin_sensors(model, data)
    pin_features = interlock_features(pins)
    pin_compression = normalized_compression(pins["pos"])
    if contact_reference_x is None:
        estimated_progress = 0.0
    else:
        contact_stage_x, contact_compliance_x = contact_reference_x
        estimated_progress = max(0.0, float(stage[0]) - float(contact_stage_x) + float(compliance[0]) - float(contact_compliance_x))
    finger_qpos: list[float] = []
    finger_qvel: list[float] = []
    for joint in hand_names.FINGER_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        finger_qpos.append(float(data.qpos[int(model.jnt_qposadr[jid])]))
        finger_qvel.append(float(data.qvel[int(model.jnt_dofadr[jid])]))
    return V40Observation(
        time_s=float(data.time),
        stage_qpos=stage,
        stage_qvel=stage_velocities(model, data),
        compliance_qpos=compliance,
        compliance_qvel=compliance_velocities(model, data),
        finger_qpos=tuple(finger_qpos),
        finger_qvel=tuple(finger_qvel),
        fingertip_touch=fingertip_touches(model, data),
        palm_touch_n=palm_touch(model, data),
        finger_actuator_force=finger_forces,
        nose_touch=nose_touches(model, data),
        seat_touch=seat_touches(model, data),
        seat_pin_pos=pins["pos"],
        seat_pin_vel=pins["vel"],
        seat_pin_touch=pins["touch"],
        seat_pin_compression=pin_compression,
        seat_pin_min_compression=float(pin_features["min_seat_compression"]),
        seat_pin_spread=float(pin_features["seat_compression_spread"]),
        seat_pin_left_right_diff=float(pin_features["left_right_diff"]),
        seat_pin_upper_lower_diff=float(pin_features["upper_lower_diff"]),
        key_interlock_margin=float(pin_features["key_interlock_margin"]),
        interlock_persistence_s=0.0,
        wrist_force=wrench["force"],
        wrist_torque=wrench["torque"],
        controller_state=state_name,
        command_history_len=command_history_len,
        contact_persistence={},
        estimated_progress_m=estimated_progress,
        finite=finite_state(data),
    )


def _active_finger_count(touches: dict[str, float], bridge_config: dict[str, Any]) -> int:
    thresholds = bridge_config["controller"]["evaluator_touch_activation_n"]
    return sum(1 for digit, value in touches.items() if float(value) >= float(thresholds[digit]))


def _success(metrics: dict[str, Any], success_cfg: dict[str, Any]) -> tuple[bool, str]:
    if metrics["controller_terminal_state"] not in v40_names.TERMINAL_STATES:
        return False, "controller_did_not_reach_terminal_state"
    if metrics["controller"] == v40_names.TACTILE_PROBE and not metrics["controller_claimed_seat"]:
        return False, "tactile_controller_did_not_claim_seat"
    if metrics["controller"] != v40_names.TACTILE_PROBE and metrics["controller_claimed_seat"]:
        return False, "non_tactile_controller_claimed_seat"
    if not metrics["finite_state"]:
        return False, "nonfinite_state"
    if not metrics["connector_free_body"] or metrics["connector_hand_equality_count"] != 0:
        return False, "connector_integrity_failure"
    if not metrics["grasp_acquired"]:
        return False, "grasp_acquisition_not_completed"
    if metrics["minimum_active_fingers_after_grasp"] < 4:
        return False, "insufficient_active_fingers_after_grasp"
    if metrics["minimum_active_fingers_during_insertion"] < 4:
        return False, "insufficient_active_fingers_during_insertion"
    if metrics["dropped"]:
        return False, "connector_drop_or_floor_contact"
    if metrics["insertion_depth_m"] < success_cfg["min_insertion_depth_m"]:
        return False, "insufficient_insertion_depth"
    if metrics["lateral_error_m"] > success_cfg["max_lateral_error_m"]:
        return False, "lateral_error_exceeds_threshold"
    if abs(metrics["roll_error_deg"]) > success_cfg["max_roll_error_deg"]:
        return False, "roll_error_exceeds_threshold"
    if abs(metrics["pitch_error_deg"]) > success_cfg["max_pitch_error_deg"]:
        return False, "pitch_error_exceeds_threshold"
    if abs(metrics["yaw_error_deg"]) > success_cfg["max_yaw_error_deg"]:
        return False, "yaw_error_exceeds_threshold"
    if metrics["seated_hold_s"] < success_cfg["min_seated_hold_s"]:
        return False, "seated_hold_not_established"
    if metrics["peak_connector_socket_force_n"] > success_cfg["max_connector_socket_force_n"]:
        return False, "insertion_force_violation"
    if metrics["peak_per_pad_force_n"] > success_cfg["max_fingertip_force_n"]:
        return False, "grip_force_violation"
    if metrics["peak_total_pad_force_n"] > success_cfg["max_total_pad_force_n"]:
        return False, "total_pad_force_violation"
    return True, "success"


def run_v40_episode(
    *,
    seed: int,
    controller: str,
    config: dict[str, Any] | None = None,
    bridge_config: dict[str, Any] | None = None,
    perturbation: BridgeSocketPerturbation | None = None,
    case: str = "nominal",
    record_telemetry: bool = False,
    model_xml_override: str | None = None,
    candidate_id: str | None = None,
    diagnostic_progress_snapshots: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    config = json.loads(json.dumps(config or load_v40_config()))
    bridge_config = bridge_config or load_bridge_config()
    perturbation = perturbation or BridgeSocketPerturbation(seed=seed)
    model = load_v40_model(perturbation, model_xml_override=model_xml_override)
    candidate_model_hash = model_hash(model_xml_override) if model_xml_override is not None else None
    data = mujoco.MjData(model)
    hand_cfg = load_hand_config()
    initialize_episode_state(model, data, hand_cfg, connector_randomization_from_bridge(perturbation))
    grasp = Phase2AGraspHandoffAdapter()
    data.ctrl[:] = grasp.initial_ctrl
    mujoco.mj_forward(model, data)

    dt = float(config["simulation"]["timestep_s"])
    control_steps = max(1, int(float(config["simulation"]["control_dt_s"]) / dt))
    max_steps = int(float(config["simulation"]["max_time_s"]) / dt)
    state_timeline: list[dict[str, Any]] = [{"time_s": 0.0, "state": "GRASP_ACQUIRE", "reason": "episode_start"}]
    commands: list[list[float]] = []
    telemetry: list[dict[str, Any]] = []
    cage_push_evaluator_trace: list[dict[str, Any]] = []
    progress_snapshots: list[dict[str, Any]] = []
    captured_progress_targets: set[float] = set()
    controller_obj: Any | None = None
    handoff_snapshot: dict[str, Any] | None = None
    grasp_acquired = False
    last_state = "GRASP_ACQUIRE"
    state_names_seen = {last_state}
    initial_connector_z = float(frame_pos(model, data, "connector_frame")[2])
    dropped = False
    seated_hold = 0.0
    peak_socket_force = 0.0
    peak_pad_force = 0.0
    peak_total_pad_force = 0.0
    pre_grasp_max_active = 0
    min_active_after_grasp = 5
    min_active_during_insertion = 5
    seen_insertion = False
    contact_confirmed = False
    jam_backoff = False
    contact_reference_x: tuple[float, float] | None = None

    for step in range(max_steps):
        if step % control_steps == 0:
            if not grasp_acquired:
                ctrl = grasp.step(model, data, float(config["simulation"]["control_dt_s"]))
                data.ctrl[:] = ctrl
                commands.append([round(float(v), 8) for v in ctrl])
                if grasp.controller.state.value != last_state:
                    last_state = grasp.controller.state.value
                    state_names_seen.add(last_state)
                    state_timeline.append({"time_s": round(float(data.time), 6), "state": last_state, "reason": grasp.controller.last_event})
                if grasp.snapshot is not None:
                    grasp_acquired = True
                    handoff_snapshot = asdict(grasp.snapshot)
                    cls = CONTROLLER_TYPES[controller]
                    controller_obj = cls(config, bridge_config, np.array(grasp.snapshot.ctrl, dtype=float), handoff_snapshot)
                    data.ctrl[:] = controller_obj.initial_ctrl()
                    last_state = "GRASP_HANDOFF"
                    state_names_seen.add(last_state)
                    state_timeline.append({"time_s": round(float(data.time), 6), "state": last_state, "reason": "phase2a_hold_handoff_latched"})
            else:
                obs = make_v40_observation(
                    model,
                    data,
                    state_name=controller_obj.state,
                    command_history_len=len(commands),
                    bridge_config=bridge_config,
                    contact_reference_x=contact_reference_x,
                )
                command = controller_obj.step(obs)
                data.ctrl[:] = command.ctrl
                commands.append([round(float(v), 8) for v in command.ctrl])
                if command.state != last_state:
                    last_state = command.state
                    state_names_seen.add(last_state)
                    state_timeline.append({"time_s": round(float(data.time), 6), "state": last_state, "reason": command.reason})
                    if last_state == "CONTACT_CONFIRM":
                        contact_confirmed = True
                        contact_reference_x = (float(obs.stage_qpos[0]), float(obs.compliance_qpos[0]))
                    if last_state == "JAM_BACKOFF":
                        jam_backoff = True
                        contact_reference_x = None

        mujoco.mj_step(model, data)
        contacts = bridge_contact_summary(model, data)
        pose_metrics = socket_relative_metrics(model, data)
        audit = contact_audit(model, data)
        v40_audit = contact_audit_v32(model, data)
        active = _active_finger_count(fingertip_touches(model, data), bridge_config)
        if not grasp_acquired:
            pre_grasp_max_active = max(pre_grasp_max_active, active)
        else:
            min_active_after_grasp = min(min_active_after_grasp, active)
            if last_state not in {"GRASP_HANDOFF", "HANDOFF_VERIFY", "PREINSERT_TRANSIT", "PREINSERT_VERIFY"}:
                seen_insertion = True
                min_active_during_insertion = min(min_active_during_insertion, active)

        peak_socket_force = max(peak_socket_force, float(v40_audit["original_connector_socket"]["peak_force_n"]))
        peak_pad_force = max(peak_pad_force, max(float(v) for v in contacts["per_pad_contact_force"].values()))
        peak_total_pad_force = max(peak_total_pad_force, float(contacts["total_actual_pad_contact_force_n"]))
        connector_z = float(frame_pos(model, data, "connector_frame")[2])
        floor_contact = any(
            ("floor" in (row["geom1"], row["geom2"]) and (str(row["geom1"]).startswith("connector_") or str(row["geom2"]).startswith("connector_")))
            for row in audit.pairs
        )
        if grasp_acquired:
            dropped = dropped or floor_contact or connector_z < (initial_connector_z + 0.020) or (audit.connector_hand_contact_count == 0)
        seat_ok = (
            pose_metrics["insertion_depth_m"] >= bridge_config["success"]["min_insertion_depth_m"]
            and pose_metrics["lateral_error_m"] <= bridge_config["success"]["max_lateral_error_m"]
            and abs(pose_metrics["roll_error_deg"]) <= bridge_config["success"]["max_roll_error_deg"]
            and abs(pose_metrics["pitch_error_deg"]) <= bridge_config["success"]["max_pitch_error_deg"]
            and abs(pose_metrics["yaw_error_deg"]) <= bridge_config["success"]["max_yaw_error_deg"]
        )
        seated_hold = seated_hold + dt if seat_ok and last_state in {"SEAT_MONITOR", "SEAT_CONFIRMED", "ATTEMPT_FINISHED"} else 0.0
        if record_telemetry and step % control_steps == 0:
            contact_cloud = connector_local_contact_cloud(model, data)
            telemetry.append(
                {
                    "time_s": round(float(data.time), 6),
                    "state": last_state,
                    "stage_qpos": [round(float(v), 8) for v in stage_positions(model, data)[:6]],
                    "stage_qvel": [round(float(v), 8) for v in stage_velocities(model, data)[:6]],
                    "nose_touch": nose_touches(model, data),
                    "seat_touch": seat_touches(model, data),
                    "active_fingers": active,
                    "pose_metrics": pose_metrics,
                    "connector_socket_contacts": contact_cloud,
                    "swept_volume": connector_swept_volume_sample(model, data),
                }
            )
        if diagnostic_progress_snapshots and grasp_acquired and contact_reference_x is not None and step % control_steps == 0:
            contact_stage_x, contact_compliance_x = contact_reference_x
            estimated_progress = max(
                0.0,
                float(stage_positions(model, data)[0])
                - float(contact_stage_x)
                + float(compliance_positions(model, data)[0])
                - float(contact_compliance_x),
            )
            for target_progress in diagnostic_progress_snapshots:
                target = float(target_progress)
                if target in captured_progress_targets or estimated_progress < target:
                    continue
                pins = pin_sensors(model, data)
                progress_snapshots.append(
                    {
                        "case": case,
                        "seed": int(seed),
                        "controller": controller,
                        "target_progress_m": target,
                        "estimated_progress_m": round(float(estimated_progress), 8),
                        "time_s": round(float(data.time), 8),
                        "state": last_state,
                        "hidden_randomization": perturbation.to_record(),
                        "qpos": [float(v) for v in data.qpos],
                        "qvel": [float(v) for v in data.qvel],
                        "ctrl": [float(v) for v in data.ctrl],
                        "stage_qpos": [float(v) for v in stage_positions(model, data)[:6]],
                        "stage_qvel": [float(v) for v in stage_velocities(model, data)[:6]],
                        "compliance_qpos": [float(v) for v in compliance_positions(model, data)[:6]],
                        "compliance_qvel": [float(v) for v in compliance_velocities(model, data)[:6]],
                        "contact_reference_x": [float(contact_stage_x), float(contact_compliance_x)],
                        "pose_metrics": pose_metrics,
                        "pin_sample": pins,
                        "pin_features": interlock_features(pins),
                        "hand_contact_audit": asdict(audit),
                    }
                )
                captured_progress_targets.add(target)
        if grasp_acquired and last_state.startswith("CAGE_PUSH") and step % control_steps == 0:
            pins = pin_sensors(model, data)
            pin_features = interlock_features(pins)
            cage_push_evaluator_trace.append(
                {
                    "time_s": round(float(data.time), 6),
                    "state": last_state,
                    "stage_qpos": [round(float(v), 8) for v in stage_positions(model, data)[:6]],
                    "stage_qvel": [round(float(v), 8) for v in stage_velocities(model, data)[:6]],
                    "pose_metrics": pose_metrics,
                    "estimated_progress_m": round(
                        float(
                            0.0
                            if contact_reference_x is None
                            else max(
                                0.0,
                                float(stage_positions(model, data)[0])
                                - float(contact_reference_x[0])
                                + float(compliance_positions(model, data)[0])
                                - float(contact_reference_x[1]),
                            )
                        ),
                        8,
                    ),
                    "active_fingers": active,
                    "fingertip_touch": fingertip_touches(model, data),
                    "wrist_wrench": wrist_wrench(model, data),
                    "pin_sample": pins,
                    "pin_features": pin_features,
                    "contact_audit": v40_audit,
                    "hand_contact_audit": asdict(audit),
                    "connector_socket_contacts": connector_local_contact_cloud(model, data),
                }
            )
        if last_state in v40_names.TERMINAL_STATES and float(data.time) > 4.2:
            min_hold_s = float(bridge_config["success"]["min_seated_hold_s"])
            if seat_ok and seated_hold < min_hold_s:
                continue
            break

    pose_metrics = socket_relative_metrics(model, data)
    contacts = bridge_contact_summary(model, data)
    final_pin_sample = pin_sensors(model, data)
    final_pin_features = interlock_features(final_pin_sample)
    final_contact_audit = contact_audit_v32(model, data)
    final_stage = stage_positions(model, data)
    final_compliance = compliance_positions(model, data)
    if contact_reference_x is None:
        final_estimated_progress_m = 0.0
        final_contact_reference_valid = False
    else:
        contact_stage_x, contact_compliance_x = contact_reference_x
        final_estimated_progress_m = max(0.0, float(final_stage[0]) - float(contact_stage_x) + float(final_compliance[0]) - float(contact_compliance_x))
        final_contact_reference_valid = True
    final_interlock_decision = combined_interlock_decision(
        final_pin_sample,
        depth_estimate_m=final_estimated_progress_m,
        grip_valid=int(min_active_after_grasp if grasp_acquired else 0) >= 4,
        force_safe=float(peak_socket_force) < float(bridge_config["success"]["max_connector_socket_force_n"]),
        config=config,
    )
    probe_triplets = list(getattr(controller_obj, "probe_triplets", [])) if controller_obj is not None else []
    enriched_triplets = []
    for index, triplet in enumerate(probe_triplets):
        row = dict(triplet)
        row.update(
            {
                "episode_id": f"{case}:{seed}:{controller}",
                "case": case,
                "seed": seed,
                "controller": controller,
                "triplet_index": index,
            }
        )
        enriched_triplets.append(row)
    controller_claimed_seat = last_state == "SEAT_CONFIRMED"
    metrics = {
        "controller": controller,
        "controller_terminal_state": last_state,
        "controller_claimed_seat": controller_claimed_seat,
        "connector_free_body": True,
        "connector_hand_equality_count": 0,
        "grasp_acquired": grasp_acquired,
        "pre_grasp_max_active_fingers": int(pre_grasp_max_active),
        "minimum_active_fingers_after_grasp": int(min_active_after_grasp if grasp_acquired else 0),
        "minimum_active_fingers_during_insertion": int(min_active_during_insertion if seen_insertion else 0),
        "dropped": bool(dropped),
        "finite_state": finite_state(data),
        "insertion_depth_m": pose_metrics["insertion_depth_m"],
        "lateral_error_m": pose_metrics["lateral_error_m"],
        "roll_error_deg": pose_metrics["roll_error_deg"],
        "pitch_error_deg": pose_metrics["pitch_error_deg"],
        "yaw_error_deg": pose_metrics["yaw_error_deg"],
        "seated_hold_s": round(float(seated_hold), 8),
        "peak_connector_socket_force_n": round(float(peak_socket_force), 8),
        "peak_per_pad_force_n": round(float(peak_pad_force), 8),
        "peak_total_pad_force_n": round(float(peak_total_pad_force), 8),
        "current_connector_socket_contacts": contacts["connector_socket"],
        "current_nose_touch": nose_touches(model, data),
        "current_seat_touch": seat_touches(model, data),
        "current_pin_sample": final_pin_sample,
        "current_pin_features": final_pin_features,
        "current_combined_interlock_decision": final_interlock_decision,
        "current_estimated_progress_m": round(float(final_estimated_progress_m), 8),
        "contact_reference_valid": final_contact_reference_valid,
        "v40_contact_audit": final_contact_audit,
        "handoff": handoff_snapshot,
        "handoff_command_hash": stable_hash(handoff_snapshot["command_hash_source"]) if handoff_snapshot else None,
        "grip_recovery_events": list(getattr(controller_obj, "recovery_events", [])) if controller_obj is not None else [],
        "probe_triplet_count": len(enriched_triplets),
        "physical_probe_reached_count": sum(1 for row in enriched_triplets if row.get("physical_probe_reached")),
        "selected_corrections": [row.get("retained_center_after") for row in enriched_triplets],
        "retained_center_final": enriched_triplets[-1].get("retained_center_after") if enriched_triplets else [0.0] * 6,
        "centered_contact_early_exit": bool(getattr(controller_obj, "_centered_early_exit", False)) if controller_obj is not None else False,
        "seat_predicate_trace": list(getattr(controller_obj, "seat_predicate_trace", [])) if controller_obj is not None else [],
        "jam_events": list(getattr(controller_obj, "jam_events", [])) if controller_obj is not None else [],
        "policy_updates": list(getattr(controller_obj, "policy_updates", [])) if controller_obj is not None else [],
        "candidate_acceptance_rows": list(getattr(controller_obj, "candidate_acceptance_rows", [])) if controller_obj is not None else [],
        "interlock_recovery_rows": list(getattr(controller_obj, "interlock_recovery_rows", [])) if controller_obj is not None else [],
        "x_reseat_rows": list(getattr(controller_obj, "x_reseat_rows", [])) if controller_obj is not None else [],
        "progressive_x_advance_rows": list(getattr(controller_obj, "progressive_x_advance_rows", [])) if controller_obj is not None else [],
        "x_rollback_events": list(getattr(controller_obj, "x_rollback_events", [])) if controller_obj is not None else [],
        "terminal_regrip_events": list(getattr(controller_obj, "terminal_regrip_events", [])) if controller_obj is not None else [],
        "terminal_candidate_score_rows": list(getattr(controller_obj, "terminal_candidate_score_rows", [])) if controller_obj is not None else [],
        "leadin_recovery_rows": list(getattr(controller_obj, "leadin_recovery_rows", [])) if controller_obj is not None else [],
        "leadin_axis_decision_rows": list(getattr(controller_obj, "leadin_axis_decision_rows", [])) if controller_obj is not None else [],
        "terminal_grip_stabilization_rows": list(getattr(controller_obj, "terminal_grip_stabilization_rows", [])) if controller_obj is not None else [],
        "final_seat_advance_rows": list(getattr(controller_obj, "final_seat_advance_rows", [])) if controller_obj is not None else [],
        "near_seat_capture_rows": list(getattr(controller_obj, "near_seat_capture_rows", [])) if controller_obj is not None else [],
        "near_seat_candidate_acceptance_rows": list(getattr(controller_obj, "near_seat_candidate_acceptance_rows", [])) if controller_obj is not None else [],
        "pin_residual_rows": list(getattr(controller_obj, "pin_residual_rows", [])) if controller_obj is not None else [],
        "cage_push_rows": list(getattr(controller_obj, "cage_push_rows", [])) if controller_obj is not None else [],
        "cage_push_trace_rows": list(getattr(controller_obj, "cage_push_trace_rows", [])) if controller_obj is not None else [],
        "cage_push_drop_risk_rows": list(getattr(controller_obj, "cage_push_drop_risk_rows", [])) if controller_obj is not None else [],
        "cage_push_evaluator_trace": cage_push_evaluator_trace,
        "diagnostic_progress_snapshots": progress_snapshots,
        "axis_decision_rows": list(getattr(controller_obj, "axis_decision_rows", [])) if controller_obj is not None else [],
        "axial_diagnostic_events": list(getattr(controller_obj, "axial_diagnostic_events", [])) if controller_obj is not None else [],
        "axial_diagnostic_used": bool(getattr(controller_obj, "_axial_diagnostic_used", False)) if controller_obj is not None else False,
        "active_seat_diagnostics": list(getattr(controller_obj, "active_seat_diagnostics", [])) if controller_obj is not None else [],
        "active_seat_result": getattr(controller_obj, "_active_seat_result", None) if controller_obj is not None else None,
        "policy_update_count": len(getattr(controller_obj, "policy_updates", [])) if controller_obj is not None else 0,
        "policy_state_final": {
            "axis_weights": {axis: round(float(value), 8) for axis, value in getattr(getattr(controller_obj, "_policy", None), "axis_weights", {}).items()},
            "axis_confidence": {axis: round(float(value), 8) for axis, value in getattr(getattr(controller_obj, "_policy", None), "axis_confidence", {}).items()},
            "contact_stability_score": round(float(getattr(getattr(controller_obj, "_policy", None), "contact_stability_score", 0.0)), 8),
            "exploration_variance": round(float(getattr(getattr(controller_obj, "_policy", None), "exploration_variance", 0.0)), 8),
            "jam_penalty_map": {axis: round(float(value), 8) for axis, value in getattr(getattr(controller_obj, "_policy", None), "jam_penalty_map", {}).items()},
        },
        "final_state": last_state,
        "state_names_seen": sorted(state_names_seen),
        "contact_acquisition_confirmed": contact_confirmed,
        "contact_acquisition_used": contact_confirmed,
        "jam_backoff_used": jam_backoff,
        "physical_probe_commanded": any(row.get("physical_probe_commanded") for row in enriched_triplets),
    }
    success, reason = _success(metrics, bridge_config["success"])
    if metrics["controller_claimed_seat"] and not success:
        reason = f"false_seat_claim:{reason}"
    metrics["evaluator_success"] = success
    metrics["evaluator_failure_reason"] = reason
    row = {
        "seed": seed,
        "case": case,
        "controller": controller,
        "candidate_id": candidate_id,
        "candidate_model_hash": candidate_model_hash,
        "model_xml_override_used": model_xml_override is not None,
        "success": success,
        "failure_reason": "success" if success else reason,
        "completion_time_s": round(float(data.time), 8),
        "hidden_randomization": perturbation.to_record(),
        "metrics": metrics,
        "state_timeline": state_timeline,
        "command_stream_hash": stable_hash(commands),
        "state_transition_sequence_hash": stable_hash(state_timeline),
        "probe_triplet_hash": stable_hash(enriched_triplets),
        "selected_correction_hash": stable_hash(metrics["selected_corrections"]),
        "jam_event_hash": stable_hash(metrics["jam_events"]),
        "final_metric_hash": stable_hash({k: v for k, v in metrics.items() if k not in {"handoff", "grip_recovery_events"}}),
        "probe_triplets": enriched_triplets,
        "telemetry": telemetry if record_telemetry else [],
    }
    row["v40_record_hash"] = stable_hash({k: v for k, v in row.items() if k != "telemetry"})
    return row


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
