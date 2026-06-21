from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from . import hand_names


class GraspState(str, Enum):
    HOME = "HOME"
    APPROACH_CRADLE = "APPROACH_CRADLE"
    PREGRASP = "PREGRASP"
    THUMB_OPPOSITION = "THUMB_OPPOSITION"
    FINGER_CONTACT = "FINGER_CONTACT"
    CONTACT_CONFIRM = "CONTACT_CONFIRM"
    FORCE_BALANCE = "FORCE_BALANCE"
    GRASP_VERIFY = "GRASP_VERIFY"
    LIFT = "LIFT"
    HOLD = "HOLD"
    TRANSPORT = "TRANSPORT"
    TUG_TEST = "TUG_TEST"
    HANDOFF_READY = "HANDOFF_READY"
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"


@dataclass(frozen=True)
class GraspObservation:
    time_s: float
    nominal_stage_targets: dict[str, tuple[float, ...]]
    stage_qpos: tuple[float, ...]
    stage_qvel: tuple[float, ...]
    compliance_qpos: tuple[float, ...]
    compliance_qvel: tuple[float, ...]
    finger_qpos: tuple[float, ...]
    finger_qvel: tuple[float, ...]
    fingertip_touch: dict[str, float]
    palm_touch_n: float
    finger_actuator_force: tuple[float, ...]
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    controller_state: str
    contact_persistence: dict[str, float]
    command_history_len: int
    finite: bool


@dataclass(frozen=True)
class GraspCommand:
    ctrl: np.ndarray
    state: GraspState
    event: str = ""


class RateLimiter:
    def __init__(self, limits: tuple[float, ...]):
        self.limits = np.array(limits, dtype=float)

    def apply(self, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = np.clip(target - current, -self.limits, self.limits)
        return current + delta


def _finger_targets(value: float) -> np.ndarray:
    targets = []
    for digit in hand_names.DIGITS:
        if digit == "thumb":
            targets.extend((0.08, value, value * 0.86, value * 0.72))
        else:
            targets.extend((0.0, value, value * 0.92, value * 0.75))
    return np.array(targets, dtype=float)


class BaseGraspController:
    name = "BaseGraspController"

    def __init__(self, config: dict[str, Any]):
        self.config = config
        limits = config["command_rate_limits"]
        self.rate_limiter = RateLimiter(
            tuple(
                [
                    limits["stage_x"],
                    limits["stage_y"],
                    limits["stage_z"],
                    limits["stage_roll"],
                    limits["stage_pitch"],
                    limits["stage_yaw"],
                ]
                + [limits["finger"]] * len(hand_names.FINGER_JOINTS)
            )
        )
        self.state = GraspState.HOME
        self.state_start_s = 0.0
        self.ctrl = np.array(config["stage_home"] + [_finger_targets(config["open_finger_target"])[i] for i in range(20)], dtype=float)
        self.history: list[dict[str, Any]] = []
        self.retry_count = 0
        self.last_event = ""

    def reset(self) -> None:
        self.state = GraspState.HOME
        self.state_start_s = 0.0
        self.ctrl = np.array(self.config["stage_home"] + list(_finger_targets(self.config["open_finger_target"])), dtype=float)
        self.history.clear()
        self.retry_count = 0
        self.last_event = ""

    def _transition(self, state: GraspState, obs: GraspObservation, event: str) -> None:
        if state != self.state:
            self.state = state
            self.state_start_s = obs.time_s
            self.last_event = event

    def _elapsed(self, obs: GraspObservation) -> float:
        return obs.time_s - self.state_start_s

    def _target(self, stage: tuple[float, ...], fingers: np.ndarray) -> np.ndarray:
        return np.array(list(stage) + list(fingers), dtype=float)

    def _command(self, obs: GraspObservation, target: np.ndarray, event: str = "") -> GraspCommand:
        self.ctrl = self.rate_limiter.apply(self.ctrl, target)
        self.history.append({"time_s": obs.time_s, "state": self.state.value, "event": event})
        return GraspCommand(ctrl=self.ctrl.copy(), state=self.state, event=event)

    def active_fingers(self, obs: GraspObservation) -> int:
        threshold = float(self.config["touch_threshold_n"])
        return sum(1 for value in obs.fingertip_touch.values() if value >= threshold)


class OpenLoopGraspBaseline(BaseGraspController):
    name = "OpenLoopGraspBaseline"

    def step(self, obs: GraspObservation) -> GraspCommand:
        event = ""
        if self.state == GraspState.HOME and self._elapsed(obs) > 0.35:
            self._transition(GraspState.APPROACH_CRADLE, obs, "timed_home_complete")
            event = self.last_event
        elif self.state == GraspState.APPROACH_CRADLE and self._elapsed(obs) > 0.95:
            self._transition(GraspState.PREGRASP, obs, "nominal_approach_complete")
            event = self.last_event
        elif self.state == GraspState.PREGRASP and self._elapsed(obs) > 0.75:
            self._transition(GraspState.FINGER_CONTACT, obs, "fixed_closure")
            event = self.last_event
        elif self.state == GraspState.FINGER_CONTACT and self._elapsed(obs) > 0.95:
            self._transition(GraspState.GRASP_VERIFY, obs, "fixed_contact_window_complete")
            event = self.last_event
        elif self.state == GraspState.GRASP_VERIFY and self._elapsed(obs) > 0.45:
            self._transition(GraspState.LIFT, obs, "nominal_lift")
            event = self.last_event
        elif self.state == GraspState.LIFT and self._elapsed(obs) > 1.15:
            self._transition(GraspState.TRANSPORT, obs, "nominal_transport")
            event = self.last_event
        elif self.state == GraspState.TRANSPORT and self._elapsed(obs) > 1.45:
            self._transition(GraspState.TUG_TEST, obs, "nominal_tug_window")
            event = self.last_event
        elif self.state == GraspState.TUG_TEST and self._elapsed(obs) > 0.42:
            self._transition(GraspState.HANDOFF_READY, obs, "handoff_pose")
            event = self.last_event
        elif self.state == GraspState.HANDOFF_READY and self._elapsed(obs) > 0.35:
            self._transition(GraspState.COMPLETE, obs, "complete")
            event = self.last_event

        fingers = _finger_targets(float(self.config["baseline_close_target"]))
        if self.state in {GraspState.HOME, GraspState.APPROACH_CRADLE}:
            fingers = _finger_targets(float(self.config["open_finger_target"]))
        stage = tuple(self.config["stage_home"])
        if self.state in {GraspState.APPROACH_CRADLE, GraspState.PREGRASP, GraspState.FINGER_CONTACT, GraspState.GRASP_VERIFY}:
            stage = tuple(self.config["stage_pregrasp"])
        elif self.state == GraspState.LIFT:
            stage = tuple(self.config["stage_lift"])
        elif self.state in {GraspState.TRANSPORT, GraspState.TUG_TEST}:
            stage = tuple(self.config["stage_transport"])
        elif self.state in {GraspState.HANDOFF_READY, GraspState.COMPLETE}:
            stage = tuple(self.config["stage_handoff"])
        return self._command(obs, self._target(stage, fingers), event)


class AdaptiveTactileGraspController(BaseGraspController):
    name = "AdaptiveTactileGraspController"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.finger_bias = {digit: 0.0 for digit in hand_names.DIGITS}
        self.contact_confirm_s = 0.0

    def reset(self) -> None:
        super().reset()
        self.finger_bias = {digit: 0.0 for digit in hand_names.DIGITS}
        self.contact_confirm_s = 0.0

    def _balanced_fingers(self, obs: GraspObservation) -> np.ndarray:
        threshold = float(self.config["touch_threshold_n"])
        inc = float(self.config["adaptive_balance_increment"])
        for digit, touch in obs.fingertip_touch.items():
            if touch < threshold:
                self.finger_bias[digit] = min(0.16, self.finger_bias[digit] + inc)
            elif touch > 12.0:
                self.finger_bias[digit] = max(-0.08, self.finger_bias[digit] - inc)
        base = float(self.config["adaptive_close_target"])
        targets = []
        for digit in hand_names.DIGITS:
            value = base + self.finger_bias[digit]
            if digit == "thumb":
                targets.extend((0.10, value, value * 0.90, value * 0.76))
            else:
                targets.extend((0.02, value, value * 0.94, value * 0.78))
        return np.array(targets, dtype=float)

    def step(self, obs: GraspObservation) -> GraspCommand:
        event = ""
        threshold = float(self.config["touch_threshold_n"])
        active = self.active_fingers(obs)
        thumb = obs.fingertip_touch["thumb"] >= threshold

        if self.state == GraspState.HOME and self._elapsed(obs) > 0.30:
            self._transition(GraspState.APPROACH_CRADLE, obs, "home_complete")
            event = self.last_event
        elif self.state == GraspState.APPROACH_CRADLE and self._elapsed(obs) > 0.85:
            self._transition(GraspState.PREGRASP, obs, "nominal_cradle_pose")
            event = self.last_event
        elif self.state == GraspState.PREGRASP and self._elapsed(obs) > 0.45:
            self._transition(GraspState.THUMB_OPPOSITION, obs, "start_thumb_opposition")
            event = self.last_event
        elif self.state == GraspState.THUMB_OPPOSITION and (thumb or self._elapsed(obs) > 0.80):
            self._transition(GraspState.FINGER_CONTACT, obs, "thumb_or_timeout")
            event = self.last_event
        elif self.state == GraspState.FINGER_CONTACT and (active >= 4 or self._elapsed(obs) > 1.25):
            self._transition(GraspState.CONTACT_CONFIRM, obs, "multi_finger_candidate")
            event = self.last_event
        elif self.state == GraspState.CONTACT_CONFIRM:
            if active >= 4 and thumb:
                self.contact_confirm_s += 0.02
            else:
                self.contact_confirm_s = 0.0
            if self.contact_confirm_s >= 0.25:
                self._transition(GraspState.FORCE_BALANCE, obs, "persistent_four_finger_contact")
                event = self.last_event
            elif self._elapsed(obs) > 1.2 and self.retry_count < int(self.config["max_regrasps"]):
                self.retry_count += 1
                self._transition(GraspState.PREGRASP, obs, "regrasp_due_to_weak_contact")
                event = self.last_event
        elif self.state == GraspState.FORCE_BALANCE and self._elapsed(obs) > 0.55:
            self._transition(GraspState.GRASP_VERIFY, obs, "balanced_force_window")
            event = self.last_event
        elif self.state == GraspState.GRASP_VERIFY and self._elapsed(obs) > 0.35:
            self._transition(GraspState.LIFT, obs, "lift_with_tactile_grip")
            event = self.last_event
        elif self.state == GraspState.LIFT and self._elapsed(obs) > 1.10:
            self._transition(GraspState.HOLD, obs, "lift_complete")
            event = self.last_event
        elif self.state == GraspState.HOLD and self._elapsed(obs) > 0.45:
            self._transition(GraspState.TRANSPORT, obs, "transport_start")
            event = self.last_event
        elif self.state == GraspState.TRANSPORT and self._elapsed(obs) > 1.35:
            self._transition(GraspState.TUG_TEST, obs, "tug_test_start")
            event = self.last_event
        elif self.state == GraspState.TUG_TEST and self._elapsed(obs) > 0.42:
            self._transition(GraspState.HANDOFF_READY, obs, "handoff_ready")
            event = self.last_event
        elif self.state == GraspState.HANDOFF_READY and self._elapsed(obs) > 0.35:
            self._transition(GraspState.COMPLETE, obs, "complete")
            event = self.last_event

        fingers = _finger_targets(float(self.config["open_finger_target"]))
        if self.state in {GraspState.THUMB_OPPOSITION, GraspState.FINGER_CONTACT, GraspState.CONTACT_CONFIRM, GraspState.FORCE_BALANCE, GraspState.GRASP_VERIFY, GraspState.LIFT, GraspState.HOLD, GraspState.TRANSPORT, GraspState.TUG_TEST, GraspState.HANDOFF_READY, GraspState.COMPLETE}:
            fingers = self._balanced_fingers(obs)
        stage = tuple(self.config["stage_home"])
        if self.state in {GraspState.APPROACH_CRADLE, GraspState.PREGRASP, GraspState.THUMB_OPPOSITION, GraspState.FINGER_CONTACT, GraspState.CONTACT_CONFIRM, GraspState.FORCE_BALANCE, GraspState.GRASP_VERIFY}:
            stage = tuple(self.config["stage_pregrasp"])
        elif self.state == GraspState.LIFT:
            stage = tuple(self.config["stage_lift"])
        elif self.state == GraspState.HOLD:
            stage = tuple(self.config["stage_lift"])
        elif self.state in {GraspState.TRANSPORT, GraspState.TUG_TEST}:
            stage = tuple(self.config["stage_transport"])
        elif self.state in {GraspState.HANDOFF_READY, GraspState.COMPLETE}:
            stage = tuple(self.config["stage_handoff"])
        return self._command(obs, self._target(stage, fingers), event)
