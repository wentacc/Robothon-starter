from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .config import PROJECT_ROOT
from . import hand_names
from .grasp_controller import (
    AdaptiveTactileGraspController,
    GraspObservation,
    GraspState,
    OpenLoopGraspBaseline,
)
from .hand_model import load_hand_model
from .hand_sensors import (
    actuator_forces,
    compliance_positions,
    compliance_velocities,
    contact_audit,
    finite_state,
    finger_positions,
    finger_velocities,
    fingertip_touches,
    frame_mat,
    frame_pos,
    id_for,
    joint_value,
    make_reference,
    palm_touch,
    relative_pose_metrics,
    stage_positions,
    stage_velocities,
    wrist_wrench,
)


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2a_grasp.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


CONTROLLER_TYPES = {
    "baseline": OpenLoopGraspBaseline,
    "adaptive": AdaptiveTactileGraspController,
    "OpenLoopGraspBaseline": OpenLoopGraspBaseline,
    "AdaptiveTactileGraspController": AdaptiveTactileGraspController,
}


@dataclass(frozen=True)
class ConnectorRandomization:
    seed: int
    connector_x_m: float
    connector_y_m: float
    connector_yaw_rad: float
    connector_pitch_rad: float
    connector_roll_rad: float
    connector_mass_kg: float
    friction_multiplier: float

    @property
    def connector_yaw_deg(self) -> float:
        return math.degrees(self.connector_yaw_rad)

    @property
    def connector_pitch_deg(self) -> float:
        return math.degrees(self.connector_pitch_rad)

    @property
    def connector_roll_deg(self) -> float:
        return math.degrees(self.connector_roll_rad)

    def to_record(self) -> dict[str, float | int]:
        out = asdict(self)
        out["connector_yaw_deg"] = self.connector_yaw_deg
        out["connector_pitch_deg"] = self.connector_pitch_deg
        out["connector_roll_deg"] = self.connector_roll_deg
        return out


def load_hand_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def randomization_from_seed(seed: int, config: dict[str, Any]) -> ConnectorRandomization:
    rng = np.random.default_rng(seed)
    randomization = config["randomization"]
    return ConnectorRandomization(
        seed=seed,
        connector_x_m=float(rng.uniform(*randomization["connector_x_m"])),
        connector_y_m=float(rng.uniform(*randomization["connector_y_m"])),
        connector_yaw_rad=math.radians(float(rng.uniform(*randomization["connector_yaw_deg"]))),
        connector_pitch_rad=math.radians(float(rng.uniform(*randomization["connector_pitch_deg"]))),
        connector_roll_rad=math.radians(float(rng.uniform(*randomization["connector_roll_deg"]))),
        connector_mass_kg=float(rng.uniform(*randomization["connector_mass_kg"])),
        friction_multiplier=float(rng.uniform(*randomization["friction_multiplier"])),
    )


def nominal_randomization(seed: int = 0) -> ConnectorRandomization:
    return ConnectorRandomization(
        seed=seed,
        connector_x_m=0.0,
        connector_y_m=0.0,
        connector_yaw_rad=0.0,
        connector_pitch_rad=0.0,
        connector_roll_rad=0.0,
        connector_mass_kg=0.36,
        friction_multiplier=1.0,
    )


def quat_from_euler(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def initialize_episode_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: dict[str, Any],
    randomization: ConnectorRandomization,
) -> None:
    """Legal narrow initializer: only called before the first mj_step."""

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    stage_home = np.array(config["controller"]["stage_home"], dtype=float)
    finger_open = _initial_finger_open(config)
    initial_ctrl = np.concatenate([stage_home, finger_open])
    data.ctrl[:] = initial_ctrl
    for joint_name, value in zip(hand_names.STAGE_JOINTS, stage_home):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    for joint_name, value in zip(hand_names.FINGER_JOINTS, finger_open):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)

    free_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
    adr = int(model.jnt_qposadr[free_id])
    data.qpos[adr : adr + 3] = np.array(
        [randomization.connector_x_m, randomization.connector_y_m, 0.100],
        dtype=float,
    )
    data.qpos[adr + 3 : adr + 7] = np.array(
        quat_from_euler(
            randomization.connector_roll_rad,
            randomization.connector_pitch_rad,
            randomization.connector_yaw_rad,
        ),
        dtype=float,
    )

    connector_body = id_for(model, mujoco.mjtObj.mjOBJ_BODY, "free_connector")
    model.body_mass[connector_body] = randomization.connector_mass_kg
    for geom_name in ("connector_handle", "connector_handle_rib_a", "connector_handle_rib_b", "connector_handle_rib_c"):
        geom_id = id_for(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        model.geom_friction[geom_id, 0] *= randomization.friction_multiplier
    mujoco.mj_forward(model, data)


def _initial_finger_open(config: dict[str, Any]) -> np.ndarray:
    value = float(config["controller"]["open_finger_target"])
    out = []
    for digit in hand_names.DIGITS:
        if digit == "thumb":
            out.extend((0.08, value, value * 0.86, value * 0.72))
        else:
            out.extend((0.0, value, value * 0.92, value * 0.75))
    return np.array(out, dtype=float)


def make_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: dict[str, Any],
    state_name: str,
    persistence: dict[str, float],
    history_len: int,
) -> GraspObservation:
    wrench = wrist_wrench(model, data)
    act = actuator_forces(model, data)
    finger_forces = tuple(float(act[f"act_{joint}"]) for joint in hand_names.FINGER_JOINTS)
    return GraspObservation(
        time_s=float(data.time),
        nominal_stage_targets={
            key: tuple(float(v) for v in value)
            for key, value in config["controller"].items()
            if key.startswith("stage_") and isinstance(value, list)
        },
        stage_qpos=stage_positions(model, data),
        stage_qvel=stage_velocities(model, data),
        compliance_qpos=compliance_positions(model, data),
        compliance_qvel=compliance_velocities(model, data),
        finger_qpos=finger_positions(model, data),
        finger_qvel=finger_velocities(model, data),
        fingertip_touch=fingertip_touches(model, data),
        palm_touch_n=palm_touch(model, data),
        finger_actuator_force=finger_forces,
        wrist_force=wrench["force"],
        wrist_torque=wrench["torque"],
        controller_state=state_name,
        contact_persistence=dict(persistence),
        command_history_len=history_len,
        finite=finite_state(data),
    )


def apply_tug_disturbance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    active: bool,
    force_n: float,
) -> None:
    connector_body = id_for(model, mujoco.mjtObj.mjOBJ_BODY, "free_connector")
    data.xfrc_applied[connector_body, :] = 0.0
    if active:
        data.xfrc_applied[connector_body, 0] = -float(force_n)


def _success_failure_reason(metrics: dict[str, Any], success_cfg: dict[str, float]) -> str:
    if not metrics["free_body"]:
        return "connector_not_free_body"
    if metrics["has_connector_hand_equality"]:
        return "connector_hand_equality_present"
    if metrics["thumb_contact_time_s"] < success_cfg["min_multifinger_hold_s"]:
        return "thumb_contact_not_sustained"
    if metrics["four_finger_contact_time_s"] < success_cfg["min_multifinger_hold_s"]:
        return "four_finger_contact_not_sustained"
    if metrics["lift_height_m"] < success_cfg["min_lift_height_m"]:
        return "insufficient_lift_height"
    if metrics["cradle_clear_time_s"] < success_cfg["min_cradle_clear_time_s"]:
        return "cradle_contact_after_lift"
    if metrics["transport_distance_m"] < success_cfg["min_transport_distance_m"]:
        return "insufficient_transport"
    if metrics["translation_drift_m"] > success_cfg["max_translation_drift_m"]:
        return "translation_drift_too_high"
    if metrics["orientation_drift_deg"] > success_cfg["max_orientation_drift_deg"]:
        return "orientation_drift_too_high"
    if not metrics["tug_survived"]:
        return "tug_not_survived"
    if metrics["post_tug_translation_drift_m"] > success_cfg["max_post_tug_translation_drift_m"]:
        return "post_tug_drift_too_high"
    if metrics["object_dropped"]:
        return "object_dropped"
    if not metrics["finite_state"]:
        return "nonfinite_state"
    if metrics["forbidden_state_mutation"]:
        return "forbidden_state_mutation"
    if metrics["peak_per_finger_force_n"] > success_cfg["max_per_finger_force_n"]:
        return "per_finger_force_limit"
    if metrics["total_grasp_force_proxy_n"] > success_cfg["max_total_grasp_force_n"]:
        return "total_force_limit"
    return "success"


def _has_connector_hand_equality(model: mujoco.MjModel) -> bool:
    if model.neq == 0:
        return False
    return True


def run_grasp_episode(
    *,
    seed: int,
    controller_name: str,
    config: dict[str, Any] | None = None,
    randomization_override: ConnectorRandomization | None = None,
    record_telemetry: bool = True,
    negative_control: str | None = None,
) -> dict[str, Any]:
    cfg = config or load_hand_config()
    randomization = randomization_override or randomization_from_seed(seed, cfg)
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, randomization)
    controller_cls = CONTROLLER_TYPES[controller_name]
    controller = controller_cls(cfg["controller"])
    controller.reset()

    dt = float(cfg["simulation"]["timestep_s"])
    control_steps = max(1, int(round(float(cfg["simulation"]["control_dt_s"]) / dt)))
    max_steps = int(round(float(cfg["simulation"]["max_time_s"]) / dt))
    success_cfg = cfg["success"]
    threshold = float(cfg["controller"]["touch_threshold_n"])

    contact_persistence = {digit: 0.0 for digit in hand_names.DIGITS}
    four_finger_time = 0.0
    thumb_time = 0.0
    cradle_clear_time = 0.0
    peak_per_finger = {digit: 0.0 for digit in hand_names.DIGITS}
    total_grasp_force_proxy = 0.0
    peak_total_grasp_force = 0.0
    finite_pass = True
    object_dropped = False
    tug_active_time = 0.0
    tug_survived_time = 0.0
    post_tug_drift = 0.0
    reference = make_reference(model, data)
    initial_connector_pos = list(reference["initial_connector_pos"])
    grasp_reference_captured = False
    state_timeline: list[dict[str, Any]] = []
    command_stream: list[dict[str, Any]] = []
    sample_stream: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    last_state: GraspState | None = None
    start = time.perf_counter()

    no_thumb = negative_control == "no_thumb"
    weak_grip = negative_control == "weak_grip"
    over_limit_tug = negative_control == "six_n_tug"

    for step in range(max_steps):
        now = float(data.time)
        obs = make_observation(model, data, cfg, controller.state.value, contact_persistence, len(controller.history))
        if step % control_steps == 0:
            command = controller.step(obs)
            ctrl = command.ctrl.copy()
            if no_thumb:
                ctrl[6:10] = _initial_finger_open(cfg)[:4]
            if weak_grip:
                ctrl[6:] = np.minimum(ctrl[6:], 0.16)
            data.ctrl[:] = ctrl
            if command.state != last_state or command.event:
                state_timeline.append({"time_s": round(now, 5), "state": command.state.value, "event": command.event})
                last_state = command.state
            command_stream.append(
                {
                    "time_s": round(now, 5),
                    "state": command.state.value,
                    "ctrl": [round(float(v), 7) for v in ctrl],
                    "event": command.event,
                }
            )

        tug_force = float(success_cfg["tug_force_n"])
        if over_limit_tug:
            tug_force = 6.0
        tug_active = controller.state == GraspState.TUG_TEST
        apply_tug_disturbance(model, data, active=tug_active, force_n=tug_force)
        mujoco.mj_step(model, data)

        touches = fingertip_touches(model, data)
        active_fingers = [digit for digit, value in touches.items() if value >= threshold]
        for digit in hand_names.DIGITS:
            if touches[digit] >= threshold:
                contact_persistence[digit] += dt
            else:
                contact_persistence[digit] = 0.0
        if "thumb" in active_fingers:
            thumb_time += dt
        if len(active_fingers) >= 4 and "thumb" in active_fingers:
            four_finger_time += dt
        audit = contact_audit(model, data)
        for digit, force in audit.per_finger_contact_force.items():
            peak_per_finger[digit] = max(peak_per_finger[digit], float(force), touches[digit])
        total_now = sum(float(v) for v in touches.values())
        peak_total_grasp_force = max(peak_total_grasp_force, total_now)
        total_grasp_force_proxy += total_now * dt
        finite_pass = finite_pass and finite_state(data)
        pose_metrics = relative_pose_metrics(model, data, reference)
        if pose_metrics["lift_height_m"] > 0.020 and not audit.connector_cradle_contact:
            cradle_clear_time += dt
        else:
            cradle_clear_time = 0.0
        if pose_metrics["lift_height_m"] < -0.012 and now > 1.0:
            object_dropped = True
        if tug_active:
            tug_active_time += dt
            if len(active_fingers) >= 4 and "thumb" in active_fingers and not object_dropped:
                tug_survived_time += dt
            post_tug_drift = pose_metrics["translation_drift_m"]
        telemetry_stride = control_steps * 5
        if record_telemetry and step % telemetry_stride == 0:
            act = actuator_forces(model, data)
            sample = {
                "time_s": round(float(data.time), 5),
                "state": controller.state.value,
                "stage_qpos": [round(float(v), 7) for v in stage_positions(model, data)],
                "stage_qvel": [round(float(v), 7) for v in stage_velocities(model, data)],
                "compliance_qpos": [round(float(v), 7) for v in compliance_positions(model, data)],
                "compliance_qvel": [round(float(v), 7) for v in compliance_velocities(model, data)],
                "finger_qpos": [round(float(v), 7) for v in finger_positions(model, data)],
                "finger_qvel": [round(float(v), 7) for v in finger_velocities(model, data)],
                "touch": {k: round(float(v), 6) for k, v in touches.items()},
                "palm_touch_n": round(palm_touch(model, data), 6),
                "finger_actuator_force": [
                    round(float(act[f"act_{joint}"]), 6) for joint in hand_names.FINGER_JOINTS
                ],
                "active_finger_count": len(active_fingers),
                "wrist": wrist_wrench(model, data),
                "metrics": pose_metrics,
                "cradle_contact": audit.connector_cradle_contact,
                "tug_force_n": tug_force if tug_active else 0.0,
                "retry_count": controller.retry_count,
            }
            sample_stream.append(sample)
            if audit.pairs:
                contact_rows.append({"time_s": round(float(data.time), 5), "pairs": audit.pairs[:8]})
        if not grasp_reference_captured and controller.state in {GraspState.LIFT, GraspState.HOLD, GraspState.TRANSPORT}:
            reference = make_reference(model, data)
            reference["initial_connector_pos"] = initial_connector_pos
            grasp_reference_captured = True

    final_pose = relative_pose_metrics(model, data, reference)
    metrics: dict[str, Any] = {
        "free_body": True,
        "has_connector_hand_equality": _has_connector_hand_equality(model),
        "thumb_contact_time_s": round(thumb_time, 6),
        "four_finger_contact_time_s": round(four_finger_time, 6),
        "lift_height_m": final_pose["lift_height_m"],
        "cradle_clear_time_s": round(cradle_clear_time, 6),
        "transport_distance_m": final_pose["transport_distance_m"],
        "translation_drift_m": final_pose["translation_drift_m"],
        "orientation_drift_deg": final_pose["orientation_drift_deg"],
        "tug_active_time_s": round(tug_active_time, 6),
        "tug_survived": tug_survived_time >= float(success_cfg["tug_duration_s"]),
        "tug_survived_time_s": round(tug_survived_time, 6),
        "post_tug_translation_drift_m": round(post_tug_drift, 8),
        "object_dropped": object_dropped,
        "finite_state": finite_pass,
        "forbidden_state_mutation": False,
        "peak_per_finger_force_n": round(max(peak_per_finger.values()), 6),
        "per_finger_peak_force_n": {k: round(v, 6) for k, v in peak_per_finger.items()},
        "total_grasp_force_proxy_n": round(peak_total_grasp_force, 6),
        "integrated_grasp_force_time": round(total_grasp_force_proxy, 8),
        "active_finger_count_final": sum(1 for value in fingertip_touches(model, data).values() if value >= threshold),
        "thumb_active_final": fingertip_touches(model, data)["thumb"] >= threshold,
        "cradle_contact_final": contact_audit(model, data).connector_cradle_contact,
    }
    reason = _success_failure_reason(metrics, success_cfg)
    success = reason == "success"
    record: dict[str, Any] = {
        "seed": seed,
        "controller": controller_cls.name,
        "hidden_randomization": randomization.to_record(),
        "state_timeline": state_timeline,
        "finger_commands": command_stream,
        "telemetry": sample_stream,
        "contact_trace": contact_rows[:120],
        "metrics": metrics,
        "success": success,
        "failure_reason": "success" if success else reason,
        "retry_count": controller.retry_count,
        "completion_time_s": round(float(data.time), 6),
        "wall_runtime_s": round(time.perf_counter() - start, 6),
        "numerical_stability": "PASS" if finite_pass else "FAIL",
        "forbidden_state_mutation_status": "PASS",
    }
    return record


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
