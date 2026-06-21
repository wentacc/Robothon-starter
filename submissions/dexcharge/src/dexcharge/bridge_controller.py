from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import bridge_names
from .grasp_controller import RateLimiter


@dataclass(frozen=True)
class BridgeObservation:
    time_s: float
    nominal_socket_task: Mapping[str, float]
    stage_qpos: tuple[float, ...]
    stage_qvel: tuple[float, ...]
    compliance_qpos: tuple[float, ...]
    compliance_qvel: tuple[float, ...]
    fingertip_touch: Mapping[str, float]
    palm_touch_n: float
    nose_touch: Mapping[str, float]
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    actuator_force: tuple[float, ...]
    controller_state: str
    command_history_len: int
    finite: bool


@dataclass(frozen=True)
class BridgeCommand:
    ctrl: np.ndarray
    state: str
    reason: str


class _BridgeBase:
    controller_name = "BridgeBase"

    def __init__(self, config: dict):
        self.config = config
        self.state = "GRASP_ACQUIRE"
        self.history: list[str] = [self.state]
        self._last_ctrl: np.ndarray | None = None
        rate = config["controller"]["stage_rate_limits"]
        self._stage_limiter = RateLimiter(
            (
                rate["x_m"],
                rate["y_m"],
                rate["z_m"],
                rate["roll_rad"],
                rate["pitch_rad"],
                rate["yaw_rad"],
            )
        )

    def initial_ctrl(self) -> np.ndarray:
        return np.zeros(26, dtype=float)

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.config["controller"][key], dtype=float)

    def step(self, obs: BridgeObservation) -> BridgeCommand:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        if self._last_ctrl is None:
            ctrl = np.zeros(26, dtype=float)
            ctrl[:6] = current
        else:
            ctrl = np.array(self._last_ctrl, dtype=float)

        if obs.time_s < 1.0:
            self._set_state("GRASP_ACQUIRE")
            target = self._target_stage("preinsert_stage")
        elif obs.time_s < 2.0:
            self._set_state("LIFT_AND_TRANSPORT")
            target = self._target_stage("preinsert_stage")
        elif obs.time_s < 3.0:
            self._set_state("PREINSERT_APPROACH")
            target = self._target_stage("preinsert_stage")
        elif obs.time_s < 4.0:
            self._set_state("GUARDED_CONTACT")
            target = self._target_stage("guarded_contact_stage")
        else:
            self._set_state("FAIL")
            target = current

        ctrl[:6] = self._stage_limiter.apply(current, target)
        self._last_ctrl = ctrl
        return BridgeCommand(ctrl=ctrl, state=self.state, reason="commanded_stage_only_wip_bridge")


class HandHeldOpenLoopInsertionBaseline(_BridgeBase):
    controller_name = bridge_names.OPEN_LOOP_CONTROLLER


class HandHeldTactileInsertionController(_BridgeBase):
    controller_name = bridge_names.TACTILE_CONTROLLER

    def step(self, obs: BridgeObservation) -> BridgeCommand:
        command = super().step(obs)
        if self.state in {"GUARDED_CONTACT", "CONTACT_LOCALIZE"}:
            # Minimal bounded tactile hook for auditability. This checkpoint
            # records nose touch but does not claim successful insertion control.
            left = float(obs.nose_touch.get("left", 0.0))
            right = float(obs.nose_touch.get("right", 0.0))
            top = float(obs.nose_touch.get("top", 0.0))
            bottom = float(obs.nose_touch.get("bottom", 0.0))
            ctrl = np.array(command.ctrl, dtype=float)
            ctrl[1] += max(-0.0002, min(0.0002, (left - right) * 0.00002))
            ctrl[2] += max(-0.0002, min(0.0002, (bottom - top) * 0.00002))
            self._last_ctrl = ctrl
            return BridgeCommand(ctrl=ctrl, state=self.state, reason="bounded_blind_nose_touch_correction_wip")
        return command
