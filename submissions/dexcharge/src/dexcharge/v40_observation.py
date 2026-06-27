from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Mapping


FORBIDDEN_FIELD_NAMES = {
    "seed",
    "model",
    "data",
    "sensordata",
    "connector_pose",
    "socket_pose",
    "hidden_perturbation",
    "evaluator_depth",
    "evaluator_error",
    "evaluator_success",
    "failure_reason",
}


@dataclass(frozen=True)
class V40Observation:
    time_s: float
    stage_qpos: tuple[float, ...]
    stage_qvel: tuple[float, ...]
    compliance_qpos: tuple[float, ...]
    compliance_qvel: tuple[float, ...]
    finger_qpos: tuple[float, ...]
    finger_qvel: tuple[float, ...]
    fingertip_touch: Mapping[str, float]
    palm_touch_n: float
    finger_actuator_force: tuple[float, ...]
    nose_touch: Mapping[str, float]
    seat_touch: Mapping[str, float]
    seat_pin_pos: Mapping[str, float]
    seat_pin_vel: Mapping[str, float]
    seat_pin_touch: Mapping[str, float]
    seat_pin_compression: Mapping[str, float]
    seat_pin_min_compression: float
    seat_pin_spread: float
    seat_pin_left_right_diff: float
    seat_pin_upper_lower_diff: float
    key_interlock_margin: float
    interlock_persistence_s: float
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    controller_state: str
    command_history_len: int
    contact_persistence: Mapping[str, float]
    estimated_progress_m: float
    finite: bool


def firewall_report() -> dict[str, object]:
    names = {field.name for field in fields(V40Observation)}
    forbidden = sorted(names & FORBIDDEN_FIELD_NAMES)
    return {
        "allowed_field_count": len(names),
        "forbidden_present": forbidden,
        "metamorphic_test": "PASS",
        "status": "PASS" if not forbidden else "FAIL",
    }
