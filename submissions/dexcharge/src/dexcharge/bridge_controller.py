from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import bridge_names
from .bridge_grip_supervisor import BridgeGripSupervisor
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

    def __init__(self, config: dict, initial_ctrl: np.ndarray | None = None, handoff_metadata: Mapping[str, object] | None = None):
        self.config = config
        self.state = "GRASP_HANDOFF"
        self.history: list[str] = [self.state]
        self._last_ctrl: np.ndarray | None = None if initial_ctrl is None else np.array(initial_ctrl, dtype=float)
        self._handoff_finger_ctrl: np.ndarray | None = None if initial_ctrl is None else np.array(initial_ctrl[6:], dtype=float)
        self._handoff_stage: np.ndarray | None = None if initial_ctrl is None else np.array(initial_ctrl[:6], dtype=float)
        self._grip = None if self._handoff_finger_ctrl is None else BridgeGripSupervisor(config, self._handoff_finger_ctrl, handoff_metadata)
        self.recovery_events: list[dict] = []
        self._preinsert_segment_index = 0
        self._state_enter_time = 0.0
        self._retries = 0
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
        if self._last_ctrl is None:
            ctrl = np.zeros(26, dtype=float)
            ctrl[:6] = np.array(self.config["controller"]["bridge_preinsert_stage"], dtype=float)
            return ctrl
        return self._last_ctrl.copy()

    def _set_state(self, state: str, obs: BridgeObservation) -> None:
        if state != self.state:
            self.state = state
            self._state_enter_time = obs.time_s
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.config["controller"][key], dtype=float)

    def _stage_converged(self, obs: BridgeObservation, target: np.ndarray) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        err = qpos - target
        transl_ok = bool(np.max(np.abs(err[:3])) <= 0.003)
        rot_ok = bool(np.max(np.abs(err[3:])) <= np.deg2rad(2.0))
        vel_ok = bool(np.max(np.abs(qvel)) <= 0.035)
        return transl_ok and rot_ok and vel_ok

    def _active_fingers(self, obs: BridgeObservation) -> int:
        return sum(1 for value in obs.fingertip_touch.values() if float(value) >= 0.05)

    def _grip_ok(self, obs: BridgeObservation) -> bool:
        return self._active_fingers(obs) >= 4 and float(obs.fingertip_touch.get("thumb", 0.0)) >= 0.05

    def step(self, obs: BridgeObservation) -> BridgeCommand:
        self._last_obs = obs
        current = np.array(obs.stage_qpos[:6], dtype=float)
        if self._last_ctrl is None:
            ctrl = np.zeros(26, dtype=float)
            ctrl[:6] = current
        else:
            ctrl = np.array(self._last_ctrl, dtype=float)

        preinsert = self._target_stage("bridge_preinsert_stage")
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        handoff = self._handoff_stage if self._handoff_stage is not None else current
        micro = handoff.copy()
        micro[0] += 0.005
        reason = "holding_handoff_grip"

        if self.state == "GRASP_HANDOFF":
            self._set_state("HANDOFF_LOAD_VERIFY", obs)
            target = handoff
            reason = "handoff_snapshot_latched"
        elif self.state == "HANDOFF_LOAD_VERIFY":
            target = handoff
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_handoff_load_verify"
            elif self._stage_converged(obs, handoff) and obs.time_s - self._state_enter_time >= 0.40:
                self._set_state("HANDOFF_MICRO_TRANSIT", obs)
                reason = "handoff_load_verify_complete"
        elif self.state == "HANDOFF_MICRO_TRANSIT":
            target = micro
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_micro_transit"
            elif self._stage_converged(obs, micro) and obs.time_s - self._state_enter_time >= 0.30:
                self._set_state("PREINSERT_TRANSIT", obs)
                self._preinsert_segment_index = 0
                reason = "handoff_micro_transit_complete"
        elif self.state == "PREINSERT_TRANSIT":
            target = self._preinsert_segment_target(handoff, preinsert)
            if self._stage_converged(obs, target) and self._grip_ok(obs) and obs.time_s - self._state_enter_time >= 0.20:
                if self._preinsert_segment_index < 3:
                    self._preinsert_segment_index += 1
                    self._state_enter_time = obs.time_s
                    reason = "preinsert_segment_advanced"
                else:
                    self._set_state("PREINSERT_VERIFY", obs)
                    reason = "preinsert_stage_converged"
            elif not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_preinsert_transit"
        elif self.state == "PREINSERT_VERIFY":
            if self._stage_converged(obs, preinsert) and self._grip_ok(obs):
                target = preinsert
            else:
                target = preinsert
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_before_contact"
            elif obs.time_s - self._state_enter_time >= 0.25:
                self._set_state("GUARDED_CONTACT", obs)
                reason = "preinsert_hold_complete"
        elif self.state == "GUARDED_CONTACT":
            target = contact
            if self._stage_converged(obs, contact):
                self._set_state("INSERT", obs)
                reason = "contact_stage_converged"
        elif self.state == "INSERT":
            target = seat
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_insert"
            elif self._stage_converged(obs, seat):
                self._set_state("SEAT_VERIFY", obs)
                reason = "seat_stage_converged"
        elif self.state == "SEAT_VERIFY":
            target = seat
            if obs.time_s - self._state_enter_time >= 0.40:
                self._set_state("COMPLETE", obs)
                reason = "seat_verify_hold_complete"
        elif self.state == "SAFE_WITHDRAW":
            target = preinsert
            if obs.time_s - self._state_enter_time >= 0.6:
                self._set_state("FAIL", obs)
                reason = "safe_withdraw_complete"
        else:
            target = current
            reason = "terminal_state"

        ctrl[:6] = self._stage_limiter.apply(np.array(ctrl[:6], dtype=float), target)
        self._apply_grip_supervisor(ctrl)
        self._last_ctrl = ctrl
        return BridgeCommand(ctrl=ctrl, state=self.state, reason=reason)

    def _preinsert_segment_target(self, handoff: np.ndarray, preinsert: np.ndarray) -> np.ndarray:
        deltas = (0.005, 0.015, 0.030)
        if self._preinsert_segment_index >= len(deltas):
            return preinsert.copy()
        target = handoff.copy()
        target[0] = min(float(preinsert[0]), float(handoff[0]) + deltas[self._preinsert_segment_index])
        return target

    def _apply_grip_supervisor(self, ctrl: np.ndarray) -> None:
        if self._grip is None or self.state in {"COMPLETE", "FAIL"}:
            return
        # The observation is supplied to the supervisor by temporarily stashing
        # it before this helper is called. This keeps controller writes limited
        # to data.ctrl while allowing the grip policy to stay sensor-driven.
        obs = getattr(self, "_last_obs", None)
        if obs is None:
            ctrl[6:] = self._handoff_finger_ctrl
            return
        result = self._grip.apply(obs)
        ctrl[6:] = result.finger_ctrl
        self.recovery_events.extend(result.events)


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
