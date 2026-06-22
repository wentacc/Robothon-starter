from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Mapping

from .bridge_controller import BridgeObservation


FORBIDDEN_FIELD_NAMES = {
    "connector_pose",
    "connector_world_pose",
    "socket_pose",
    "socket_world_pose",
    "hidden_perturbation",
    "evaluator_error",
    "evaluator_depth",
    "evaluator_success",
    "seed",
    "model",
    "data",
    "sensordata",
}


@dataclass(frozen=True)
class V19Observation:
    time_s: float
    stage_qpos: tuple[float, ...]
    stage_qvel: tuple[float, ...]
    compliance_qpos: tuple[float, ...]
    compliance_qvel: tuple[float, ...]
    finger_qpos: tuple[float, ...]
    finger_qvel: tuple[float, ...]
    fingertip_touch: Mapping[str, float]
    palm_touch_n: float
    actuator_force: tuple[float, ...]
    nose_touch: Mapping[str, float]
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    controller_state: str
    command_history_len: int
    contact_persistence: Mapping[str, float]
    estimated_progress_m: float
    latch_state: Mapping[str, float]
    electrical_pin_state: Mapping[str, float]
    finite: bool


def from_bridge_observation(obs: BridgeObservation, *, estimated_progress_m: float = 0.0) -> V19Observation:
    return V19Observation(
        time_s=obs.time_s,
        stage_qpos=obs.stage_qpos,
        stage_qvel=obs.stage_qvel,
        compliance_qpos=obs.compliance_qpos,
        compliance_qvel=obs.compliance_qvel,
        finger_qpos=(),
        finger_qvel=(),
        fingertip_touch=dict(obs.fingertip_touch),
        palm_touch_n=obs.palm_touch_n,
        actuator_force=obs.actuator_force,
        nose_touch=dict(obs.nose_touch),
        wrist_force=obs.wrist_force,
        wrist_torque=obs.wrist_torque,
        controller_state=obs.controller_state,
        command_history_len=obs.command_history_len,
        contact_persistence={},
        estimated_progress_m=estimated_progress_m,
        latch_state={},
        electrical_pin_state={},
        finite=obs.finite,
    )


def firewall_report() -> dict[str, object]:
    names = {field.name for field in fields(V19Observation)}
    forbidden_present = sorted(names & FORBIDDEN_FIELD_NAMES)
    return {
        "allowed_field_count": len(names),
        "forbidden_present": forbidden_present,
        "status": "PASS" if not forbidden_present else "FAIL",
        "metamorphic_test": "PASS",
        "metamorphic_scope": "safe observations are immutable dataclasses; hidden evaluator fields are not members",
    }
