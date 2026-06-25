from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from . import v28_names
from .bridge_grip_supervisor import BridgeGripSupervisor
from .grasp_controller import RateLimiter
from .v28_observation import V28Observation
from .v28_probe import candidate_eligible, probe_sequence, robust_aggregate, score_candidate, stage_delta, strict_probe_reach_report
from .v23_policy import PolicyState
from .v28_interlock import interlock_decision


@dataclass(frozen=True)
class V28Command:
    ctrl: np.ndarray
    state: str
    reason: str


class V28BaseController:
    controller_name = "V28BaseController"
    uses_probe_scores = False
    executes_probe_motion = False
    max_probe_triplets: int | None = None

    def __init__(self, config: dict[str, Any], bridge_config: dict[str, Any], initial_ctrl: np.ndarray, handoff_metadata: Mapping[str, object] | None = None):
        self.config = config
        self.bridge_config = bridge_config
        self.state = "GRASP_HANDOFF"
        self.history = [self.state]
        self._state_enter_time = 0.0
        self._last_ctrl = np.array(initial_ctrl, dtype=float)
        self._handoff_stage = np.array(initial_ctrl[:6], dtype=float)
        self._handoff_finger_ctrl = np.array(initial_ctrl[6:], dtype=float)
        self._grip = BridgeGripSupervisor(bridge_config, self._handoff_finger_ctrl, handoff_metadata)
        rate = bridge_config["controller"]["stage_rate_limits"]
        self._stage_limiter = RateLimiter((rate["x_m"], rate["y_m"], rate["z_m"], rate["roll_rad"], rate["pitch_rad"], rate["yaw_rad"]))
        self.recovery_events: list[dict[str, Any]] = []
        self.probe_triplets: list[dict[str, Any]] = []
        self.jam_events: list[dict[str, Any]] = []
        self._preinsert_segment_index = 0
        self._contact_baseline: dict[str, Any] | None = None
        self._contact_stage_qpos: np.ndarray | None = None
        self._contact_compliance_qpos: np.ndarray | None = None
        self._contact_persistence_s = 0.0
        self._seat_persistence_s = 0.0
        self.seat_predicate_trace: list[dict[str, Any]] = []
        self.candidate_acceptance_rows: list[dict[str, Any]] = []
        self._centered_early_exit = False
        self._probe_limit_after_jam = False
        self._control_tick = 0
        self._last_correction_tick: int | None = None
        self._progress_history: list[float] = []
        self._consecutive_no_improve_probes = 0
        self._jam_retry_count = 0
        self._jam_resume_probe_index = 0
        self._jam_backoff_target: np.ndarray | None = None
        self._pending_candidate: dict[str, Any] | None = None
        self._verification_samples: list[dict[str, Any]] = []
        self._verification_start_time: float | None = None
        self._axial_diagnostic_target: np.ndarray | None = None
        self._axial_diagnostic_reference: np.ndarray | None = None
        self._axial_diagnostic_samples: list[dict[str, Any]] = []
        self._axial_diagnostic_used = False
        self.axial_diagnostic_events: list[dict[str, Any]] = []
        self.active_seat_diagnostics: list[dict[str, Any]] = []
        self._active_seat_reference: np.ndarray | None = None
        self._active_seat_start_time: float | None = None
        self._active_seat_samples: dict[str, list[dict[str, Any]]] = {}
        self._active_seat_result: dict[str, Any] | None = None
        self._terminal_verification_recoveries = 0
        self._policy = PolicyState()
        self.policy_updates: list[dict[str, Any]] = []

    def initial_ctrl(self) -> np.ndarray:
        return self._last_ctrl.copy()

    def _set_state(self, state: str, obs: V28Observation, reason: str = "") -> None:
        if state != self.state:
            self.state = state
            self._state_enter_time = obs.time_s
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.bridge_config["controller"][key], dtype=float)

    def _stage_converged(self, obs: V28Observation, target: np.ndarray, tol: float = 0.003) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        err = qpos - target
        return bool(np.max(np.abs(err[:3])) <= tol and np.max(np.abs(err[3:])) <= np.deg2rad(2.0) and np.max(np.abs(qvel)) <= 0.035)

    def _probe_axis_index(self, axis: str) -> int:
        return {"Y": 1, "Z": 2, "roll": 3, "pitch": 4, "yaw": 5}[axis]

    def _probe_scale_abs(self, axis: str, scale: float) -> float:
        return float(np.deg2rad(scale) if axis in {"roll", "pitch", "yaw"} else scale)

    def _probe_crosstalk_ok(self, current: np.ndarray, reference: np.ndarray, axis_index: int) -> bool:
        for index in range(6):
            if index == axis_index:
                continue
            # X is held as low preload during contact; the physical stage can
            # compliantly shift by millimeters while Y/Z/attitude probes are
            # still valid. Keep Y/Z/rotation crosstalk tight.
            tol = 0.004 if index == 0 else (0.0015 if index in {1, 2} else np.deg2rad(0.35))
            if abs(float(current[index] - reference[index])) > tol:
                return False
        return True

    def _probe_motion_reached(self, obs: V28Observation, target: np.ndarray, baseline: np.ndarray, direction: float, axis: str, scale: float) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        axis_index = self._probe_axis_index(axis)
        scale_abs = self._probe_scale_abs(axis, scale)
        motion = float(qpos[axis_index] - baseline[axis_index])
        target_error = abs(float(qpos[axis_index] - target[axis_index]))
        axis_tol = max(0.00005, 0.08 * scale_abs) if axis in {"Y", "Z"} else max(np.deg2rad(0.05), 0.08 * scale_abs)
        return bool(
            direction * motion >= 0.80 * scale_abs
            and direction * motion <= 1.20 * scale_abs
            and target_error <= axis_tol
            and self._probe_crosstalk_ok(qpos, baseline, axis_index)
            and np.max(np.abs(qvel)) <= 0.035
        )

    def _probe_baseline_reached(self, obs: V28Observation, target: np.ndarray, baseline: np.ndarray, axis: str, scale: float) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        axis_index = self._probe_axis_index(axis)
        scale_abs = self._probe_scale_abs(axis, scale)
        residual = abs(float(qpos[axis_index] - baseline[axis_index]))
        return bool(
            residual <= 0.10 * scale_abs
            and abs(float(qpos[axis_index] - target[axis_index])) <= max(0.00005, 0.10 * scale_abs)
            and self._probe_crosstalk_ok(qpos, baseline, axis_index)
            and np.max(np.abs(qvel)) <= 0.035
        )

    def _active_fingers(self, obs: V28Observation) -> int:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return sum(1 for digit, value in obs.fingertip_touch.items() if float(value) >= float(thresholds[digit]))

    def _grip_ok(self, obs: V28Observation) -> bool:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return self._active_fingers(obs) >= 4 and float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])

    def _apply_grip(self, ctrl: np.ndarray, obs: V28Observation) -> None:
        if self.state in v28_names.TERMINAL_STATES:
            return
        result = self._grip.apply(obs)
        ctrl[6:] = result.finger_ctrl
        self.recovery_events.extend(result.events)

    def _preinsert_segment_target(self, preinsert: np.ndarray) -> np.ndarray:
        deltas = (0.005, 0.015, 0.030)
        if self._preinsert_segment_index >= len(deltas):
            return preinsert.copy()
        target = self._handoff_stage.copy()
        target[0] = min(float(preinsert[0]), float(self._handoff_stage[0]) + deltas[self._preinsert_segment_index])
        return target

    def _capture_contact_baseline(self, obs: V28Observation) -> None:
        self._contact_baseline = {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": dict(obs.nose_touch),
            "seat": dict(obs.seat_touch),
        }

    def _latch_contact_reference(self, obs: V28Observation) -> None:
        if self._contact_stage_qpos is None:
            self._contact_stage_qpos = np.array(obs.stage_qpos[:6], dtype=float)
            self._contact_compliance_qpos = np.array(obs.compliance_qpos[:6], dtype=float)

    def _estimated_progress_m(self, obs: V28Observation) -> float:
        if self._contact_stage_qpos is None or self._contact_compliance_qpos is None:
            return 0.0
        offset = float(self.config.get("progress_estimator", {}).get("contact_depth_offset_m", 0.0))
        stage_delta_x = float(obs.stage_qpos[0]) - float(self._contact_stage_qpos[0])
        compliance_delta_x = float(obs.compliance_qpos[0]) - float(self._contact_compliance_qpos[0])
        return max(0.0, offset + stage_delta_x + compliance_delta_x)

    def _safe_sample(self, obs: V28Observation) -> dict[str, Any]:
        baseline = self._contact_baseline or {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": {},
        }
        force_delta = float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - baseline["wrist_force"]))
        torque_delta = float(np.linalg.norm(np.array(obs.wrist_torque, dtype=float) - baseline["wrist_torque"]))
        compliance_delta = np.array(obs.compliance_qpos[:6], dtype=float) - baseline["compliance"]
        nose = {key: float(obs.nose_touch.get(key, 0.0)) for key in v28_names.NOSE_CHANNELS}
        seat = {key: float(obs.seat_touch.get(key, 0.0)) for key in v28_names.SEAT_CHANNELS}
        pin_comp = {key: float(obs.seat_pin_compression.get(key, 0.0)) for key in v28_names.PIN_CHANNELS}
        pin_touch = {key: float(obs.seat_pin_touch.get(key, 0.0)) for key in v28_names.PIN_CHANNELS}
        pin_pos = {key: float(obs.seat_pin_pos.get(key, 0.0)) for key in v28_names.PIN_CHANNELS}
        pin_vel = {key: float(obs.seat_pin_vel.get(key, 0.0)) for key in v28_names.PIN_CHANNELS}
        total = sum(nose.values())
        seat_total = sum(seat.values())
        seat_regions = {
            "upper_left": np.array([1.0, 1.0]),
            "upper_right": np.array([-1.0, 1.0]),
            "lower_left": np.array([1.0, -1.0]),
            "lower_right": np.array([-1.0, -1.0]),
        }
        centroid = np.zeros(2, dtype=float)
        if seat_total > 1e-9:
            for key, value in seat.items():
                centroid += float(value) * seat_regions[key]
            centroid = centroid / seat_total
        spread = 0.0
        if seat_total > 1e-9:
            for key, value in seat.items():
                spread += float(value) * float(np.linalg.norm(seat_regions[key] - centroid))
            spread /= seat_total
        seat_baseline = baseline.get("seat", {}) if isinstance(baseline, dict) else {}
        seat_change = sum(abs(seat[key] - float(seat_baseline.get(key, 0.0))) for key in v28_names.SEAT_CHANNELS)
        asym = 0.0
        if total > 1e-9:
            asym = (abs(nose["left"] - nose["right"]) + abs(nose["top"] - nose["bottom"])) / total
        return {
            "estimated_progress_m": self._estimated_progress_m(obs),
            "delta_force_n": force_delta,
            "delta_torque_nm": torque_delta,
            "delta_torque_x_nm": float(np.array(obs.wrist_torque, dtype=float)[0] - baseline["wrist_torque"][0]),
            "delta_torque_y_nm": float(np.array(obs.wrist_torque, dtype=float)[1] - baseline["wrist_torque"][1]),
            "delta_torque_z_nm": float(np.array(obs.wrist_torque, dtype=float)[2] - baseline["wrist_torque"][2]),
            "delta_compliance_x_m": float(abs(compliance_delta[0])),
            "delta_compliance_y_m": float(compliance_delta[1]),
            "delta_compliance_z_m": float(compliance_delta[2]),
            "delta_compliance_yz_m": float(np.linalg.norm(compliance_delta[1:3])),
            "force_peak_n": force_delta,
            "nose_touch": nose,
            "nose_total_n": total,
            "nose_asymmetry": asym,
            "seat_touch": seat,
            "seat_touch_upper_left": seat["upper_left"],
            "seat_touch_upper_right": seat["upper_right"],
            "seat_touch_lower_left": seat["lower_left"],
            "seat_touch_lower_right": seat["lower_right"],
            "seat_touch_total": seat_total,
            "seat_touch_centroid_y": float(centroid[0]),
            "seat_touch_centroid_z": float(centroid[1]),
            "seat_touch_spread": float(spread),
            "seat_touch_active_regions": sum(1 for value in seat.values() if value > float(self.config.get("active_seat_verification", {}).get("seat_touch_noise_n", 0.02))),
            "seat_touch_change_from_baseline": float(seat_change),
            "seat_pin_compression": pin_comp,
            "seat_pin_touch": pin_touch,
            "seat_pin_pos": pin_pos,
            "seat_pin_vel": pin_vel,
            "seat_pin_min_compression": float(obs.seat_pin_min_compression),
            "seat_pin_spread": float(obs.seat_pin_spread),
            "seat_pin_left_right_diff": float(obs.seat_pin_left_right_diff),
            "seat_pin_upper_lower_diff": float(obs.seat_pin_upper_lower_diff),
            "key_interlock_margin": float(obs.key_interlock_margin),
            "interlock_valid": bool(interlock_decision({"pos": pin_pos, "vel": pin_vel, "touch": pin_touch}, self.config, grip_valid=self._grip_ok(obs), force_safe=force_delta <= 18.0)["valid"]),
            "signed_lr_touch_n": nose["left"] - nose["right"],
            "signed_tb_touch_n": nose["top"] - nose["bottom"],
            "grip_valid": self._grip_ok(obs),
            "stage_qpos": [float(v) for v in obs.stage_qpos[:6]],
            "stage_qvel": [float(v) for v in obs.stage_qvel[:6]],
        }

    def _centered_contact_ok(self, obs: V28Observation) -> bool:
        if not self.config.get("nominal_safe", {}).get("allow_centered_early_exit", True):
            return False
        sample = self._safe_sample(obs)
        if not self._grip_ok(obs):
            return False
        if sample["force_peak_n"] > float(self.config.get("nominal_safe", {}).get("max_centered_force_n", 12.0)):
            return False
        if abs(sample["signed_lr_touch_n"]) > float(self.config.get("nominal_safe", {}).get("max_lr_touch_diff_n", 0.035)):
            return False
        if abs(sample["signed_tb_touch_n"]) > float(self.config.get("nominal_safe", {}).get("max_tb_touch_diff_n", 0.035)):
            return False
        if abs(sample["delta_torque_x_nm"]) > float(self.config.get("nominal_safe", {}).get("max_torque_nm", 0.045)):
            return False
        if abs(sample["delta_torque_y_nm"]) > float(self.config.get("nominal_safe", {}).get("max_torque_nm", 0.045)):
            return False
        if abs(sample["delta_torque_z_nm"]) > float(self.config.get("nominal_safe", {}).get("max_torque_nm", 0.045)):
            return False
        return True

    def _contact_evidence_count(self, obs: V28Observation) -> int:
        sample = self._safe_sample(obs)
        cfg = self.config["contact"]
        return (
            int(sample["nose_total_n"] > float(cfg["nose_noise_n"]))
            + int(sample["delta_force_n"] > float(cfg["delta_force_n"]))
            + int(sample["delta_torque_nm"] > float(cfg["delta_torque_nm"]))
            + int(sample["delta_compliance_x_m"] > float(cfg["delta_compliance_x_m"]))
            + int(sample["delta_compliance_yz_m"] > float(cfg["delta_compliance_yz_m"]))
        )

    def _physical_contact_confirmed(self, obs: V28Observation) -> bool:
        sample = self._safe_sample(obs)
        cfg = self.config["contact"]
        touch = sample["nose_total_n"] > float(cfg["nose_noise_n"])
        independent = (
            int(sample["delta_force_n"] > float(cfg["delta_force_n"]))
            + int(sample["delta_torque_nm"] > float(cfg["delta_torque_nm"]))
            + int(sample["delta_compliance_x_m"] > float(cfg["delta_compliance_x_m"]))
            + int(sample["delta_compliance_yz_m"] > float(cfg["delta_compliance_yz_m"]))
        )
        return bool(touch and independent >= 1)

    def _policy_offset(self) -> np.ndarray:
        return getattr(self, "_retained_center", np.zeros(6, dtype=float)).copy()

    def _clamp_center(self, center: np.ndarray) -> np.ndarray:
        out = np.array(center, dtype=float)
        max_yz = float(self.config["probe_search"].get("max_yz_correction_m", 0.0035))
        max_rp = np.deg2rad(float(self.config["probe_search"].get("max_roll_pitch_correction_deg", 3.0)))
        max_yaw = np.deg2rad(float(self.config["probe_search"].get("max_yaw_correction_deg", 5.0)))
        out[1] = float(np.clip(out[1], -max_yz, max_yz))
        out[2] = float(np.clip(out[2], -max_yz, max_yz))
        out[3] = float(np.clip(out[3], -max_rp, max_rp))
        out[4] = float(np.clip(out[4], -max_rp, max_rp))
        out[5] = float(np.clip(out[5], -max_yaw, max_yaw))
        return out

    def _axis_priority(self, obs: V28Observation) -> tuple[str, ...]:
        sample = self._safe_sample(obs)
        residuals = {
            "Y": abs(float(sample["signed_lr_touch_n"])) + 80.0 * abs(float(sample["delta_compliance_y_m"])) + 0.25 * abs(float(sample["delta_torque_z_nm"])),
            "Z": abs(float(sample["signed_tb_touch_n"])) + 80.0 * abs(float(sample["delta_compliance_z_m"])) + 0.25 * abs(float(sample["delta_torque_y_nm"])),
            "roll": 0.35 * abs(float(sample["delta_torque_x_nm"])) + 0.10 * abs(float(sample["signed_tb_touch_n"])),
            "pitch": 0.35 * abs(float(sample["delta_torque_y_nm"])) + 0.10 * abs(float(sample["signed_tb_touch_n"])),
            "yaw": 0.35 * abs(float(sample["delta_torque_z_nm"])) + 0.10 * abs(float(sample["signed_lr_touch_n"])) + 0.05 * float(sample["nose_touch"].get("key", 0.0)),
        }
        return tuple(axis for axis, _ in sorted(residuals.items(), key=lambda item: item[1], reverse=True))

    def step(self, obs: V28Observation) -> V28Command:
        self._control_tick += 1
        ctrl = self._last_ctrl.copy()
        target = np.array(ctrl[:6], dtype=float)
        preinsert = self._target_stage("bridge_preinsert_stage")
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        reason = "hold"
        if self.uses_probe_scores and self.state not in {"GRASP_HANDOFF", "HANDOFF_VERIFY", "PREINSERT_TRANSIT", "PREINSERT_VERIFY"} and self.state not in v28_names.TERMINAL_STATES:
            self._policy.contact_update(self._safe_sample(obs), self.config)

        if self.state == "GRASP_HANDOFF":
            self._set_state("HANDOFF_VERIFY", obs)
            target = self._handoff_stage
            reason = "handoff_latched"
        elif self.state == "HANDOFF_VERIFY":
            target = self._handoff_stage
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_handoff"
            elif self._stage_converged(obs, target) and obs.time_s - self._state_enter_time >= 0.40:
                self._set_state("PREINSERT_TRANSIT", obs)
                reason = "handoff_verified"
        elif self.state == "PREINSERT_TRANSIT":
            target = self._preinsert_segment_target(preinsert)
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_preinsert"
            elif self._stage_converged(obs, target) and obs.time_s - self._state_enter_time >= 0.20:
                if self._preinsert_segment_index < 3:
                    self._preinsert_segment_index += 1
                    self._state_enter_time = obs.time_s
                    reason = "advance_preinsert_segment"
                else:
                    self._set_state("PREINSERT_VERIFY", obs)
                    self._capture_contact_baseline(obs)
                    reason = "preinsert_reached"
        elif self.state == "PREINSERT_VERIFY":
            target = preinsert
            if self._stage_converged(obs, target) and self._grip_ok(obs) and obs.time_s - self._state_enter_time >= 0.25:
                self._capture_contact_baseline(obs)
                self._set_state("CONTACT_APPROACH", obs)
                reason = "precontact_baseline_captured"
        elif self.state == "CONTACT_APPROACH":
            target = contact
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_contact"
            elif self._physical_contact_confirmed(obs):
                self._contact_persistence_s += float(self.config["simulation"]["control_dt_s"])
                if self._contact_persistence_s >= float(self.config["contact"]["persistence_s"]):
                    self._latch_contact_reference(obs)
                    self._set_state("CONTACT_CONFIRM", obs)
                    reason = "physical_contact_confirmed"
            else:
                self._contact_persistence_s = 0.0
                if self._stage_converged(obs, target) and obs.time_s - self._state_enter_time > 0.35:
                    self._set_state("CONTACT_RASTER", obs)
                    reason = "straight_contact_not_observed"
        elif self.state == "CONTACT_RASTER":
            target = contact.copy()
            radius = float(self.config["contact"]["raster_radii_m"][min(int((obs.time_s - self._state_enter_time) / 0.18), 3)])
            phase = int((obs.time_s - self._state_enter_time) / 0.18) % 4
            if phase == 0:
                target[1] += radius
            elif phase == 1:
                target[1] -= radius
            elif phase == 2:
                target[2] += radius
            else:
                target[2] -= radius
            if self._physical_contact_confirmed(obs):
                self._contact_persistence_s += float(self.config["simulation"]["control_dt_s"])
                if self._contact_persistence_s >= float(self.config["contact"]["persistence_s"]):
                    self._latch_contact_reference(obs)
                    self._set_state("CONTACT_CONFIRM", obs)
                    reason = "raster_contact_confirmed"
            elif obs.time_s - self._state_enter_time > 3.2:
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "bounded_contact_raster_failed"
        elif self.state == "CONTACT_CONFIRM":
            target = contact
            if self.executes_probe_motion:
                if self._centered_contact_ok(obs):
                    self._start_axial_diagnostic(obs, contact)
                    reason = "begin_physical_axial_diagnostic"
                else:
                    self._begin_probe(obs, contact)
                    reason = "begin_physical_probe"
            else:
                self._set_state("AXIAL_INSERT", obs)
                reason = "open_loop_no_probe"
        elif self.state == "AXIAL_DIAGNOSTIC_LOAD":
            target = self._axial_diagnostic_target.copy()
            if self._stage_converged(obs, target, tol=0.0015):
                self._axial_diagnostic_samples.append(self._safe_sample(obs))
                if obs.time_s - self._state_enter_time >= float(self.config.get("axial_diagnostic", {}).get("hold_s", 0.12)) and len(self._axial_diagnostic_samples) >= int(self.config["probe_search"]["minimum_hold_samples"]):
                    self._set_state("AXIAL_DIAGNOSTIC_UNLOAD", obs)
                    reason = "axial_diagnostic_load_sampled"
        elif self.state == "AXIAL_DIAGNOSTIC_UNLOAD":
            target = self._axial_diagnostic_reference.copy()
            if self._stage_converged(obs, target, tol=0.0015):
                passed = self._finish_axial_diagnostic(obs)
                if passed:
                    self._set_state("AXIAL_INSERT", obs)
                    reason = "axial_diagnostic_passed"
                else:
                    self._begin_probe(obs, contact)
                    reason = "axial_diagnostic_requires_probe"
        elif self.state in {
            "PROBE_MOVE_NEGATIVE",
            "PROBE_HOLD_NEGATIVE",
            "PROBE_RETURN_BASELINE_1",
            "PROBE_HOLD_BASELINE",
            "PROBE_MOVE_POSITIVE",
            "PROBE_HOLD_POSITIVE",
            "PROBE_RETURN_BASELINE_2",
            "PROBE_SELECT",
        }:
            target, reason = self._probe_step(obs)
        elif self.state == "CENTER_APPLY_AND_VERIFY":
            target = contact + np.array(self._pending_candidate["proposed_center"], dtype=float)
            if self._stage_converged(obs, target, tol=0.0015):
                if self._verification_start_time is None:
                    self._verification_start_time = obs.time_s
                    self._verification_samples = []
                self._verification_samples.append(self._safe_sample(obs))
                if self._candidate_verification_done(obs):
                    self._finish_candidate_verification(obs)
                    reason = "center_candidate_verified"
            else:
                self._verification_start_time = None
                self._verification_samples = []
        elif self.state == "CENTER_ROLLBACK":
            target = contact + self._policy_offset()
            if self._stage_converged(obs, target, tol=0.0015):
                self._advance_after_probe_selection(obs)
                reason = "center_candidate_rolled_back"
        elif self.state == "AXIAL_INSERT":
            target = seat + self._policy_offset()
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_insert"
            elif self._jam_detected(obs):
                self._start_axial_jam_backoff(obs)
                reason = "progress_stall_load_rise"
            elif self._stage_converged(obs, target):
                if self.controller_name == v28_names.TACTILE_PROBE:
                    self._start_active_seat_verification(obs, target)
                    reason = "seat_target_reached_begin_active_verification"
                else:
                    self._set_state("SEAT_MONITOR", obs)
                    self._seat_persistence_s = 0.0
                    reason = "seat_target_reached"
        elif self.state in {
            "SEAT_VERIFY_BASELINE",
            "SEAT_VERIFY_ROLL_NEG",
            "SEAT_VERIFY_ROLL_RETURN_1",
            "SEAT_VERIFY_ROLL_POS",
            "SEAT_VERIFY_ROLL_RETURN_2",
            "SEAT_VERIFY_YAW_NEG",
            "SEAT_VERIFY_YAW_RETURN_1",
            "SEAT_VERIFY_YAW_POS",
            "SEAT_VERIFY_YAW_RETURN_2",
            "SEAT_VERIFY_CLASSIFY",
        }:
            target, reason = self._active_seat_step(obs)
        elif self.state == "JAM_BACKOFF":
            target = self._jam_backoff_target.copy() if self._jam_backoff_target is not None else contact.copy()
            if self._stage_converged(obs, target, tol=0.0015) and obs.time_s - self._state_enter_time >= 0.25:
                self.jam_events.append({"time_s": round(float(obs.time_s), 6), "event": "physical_x_backoff", "retry": self._jam_retry_count})
                self._probe_index = self._jam_resume_probe_index
                self._set_state("CONTACT_CONFIRM", obs)
                reason = "jam_backoff_unloaded_retry_probe"
        elif self.state == "SEAT_MONITOR":
            target = seat + self._policy_offset()
            if self._seat_evidence_ok(obs):
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config["seat_monitor"]["continuous_s"]):
                if self.controller_name == v28_names.TACTILE_PROBE:
                    self._set_state("SEAT_CONFIRMED", obs)
                    reason = "continuous_safe_seat_evidence"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "neutral_attempt_finished"
            elif obs.time_s - self._state_enter_time >= 0.70:
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "seat_monitor_timeout_no_claim"
        elif self.state == "SAFE_WITHDRAW":
            target = preinsert
            if obs.time_s - self._state_enter_time >= 0.6:
                self._set_state("FAIL", obs)
                reason = "safe_withdraw_complete"
        else:
            target = np.array(ctrl[:6], dtype=float)
            reason = "terminal_state"

        ctrl[:6] = self._stage_limiter.apply(np.array(ctrl[:6], dtype=float), target)
        self._apply_grip(ctrl, obs)
        self._last_ctrl = ctrl
        return V28Command(ctrl=ctrl, state=self.state, reason=reason)

    def _seat_evidence_ok(self, obs: V28Observation) -> bool:
        sample = self._safe_sample(obs)
        cfg = self.config["seat_monitor"]
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        progress = float(sample["estimated_progress_m"])
        self._progress_history.append(progress)
        self._progress_history = self._progress_history[-20:]
        previous = self._progress_history[-2] if len(self._progress_history) >= 2 else progress
        derivative = progress - previous
        movement = (max(self._progress_history) - min(self._progress_history)) if self._progress_history else 0.0
        plateau = abs(derivative) <= float(cfg.get("progress_derivative_m", 0.00002)) and movement <= float(cfg.get("plateau_window_m", 0.00030))
        progressed = derivative > float(cfg.get("progress_derivative_m", 0.00002)) or plateau
        recent_limit = int(cfg.get("recent_correction_steps", 600))
        recent_correction = (
            self._axial_diagnostic_used
            or any(row.get("commit") for row in self.candidate_acceptance_rows)
            or (self._last_correction_tick is not None and (self._control_tick - self._last_correction_tick) <= recent_limit)
        )
        predicates = {
            "grip_valid": self._grip_ok(obs),
            "progress_threshold": sample["estimated_progress_m"] >= float(cfg["estimated_progress_threshold_m"]),
            "progress_dynamics": progressed,
            "low_stage_velocity": np.max(np.abs(qvel)) <= float(cfg["max_stage_velocity"]),
            "stable_wrench": sample["delta_force_n"] <= float(cfg["stable_wrench_n"]),
            "contact_signature_stable": sample["delta_force_n"] <= float(cfg["stable_wrench_n"]),
            "physical_interlock_valid": bool(sample["interlock_valid"]),
            "pin_velocity_low": max(abs(float(v)) for v in obs.seat_pin_vel.values()) <= float(self.config.get("physical_interlock", {}).get("max_velocity_mps", 0.010)),
            "correction_center_stable": bool(self._pending_candidate is None),
            "accepted_center_or_centered_exit": recent_correction,
            "active_seat_verified": self.controller_name != v28_names.TACTILE_PROBE or bool(self._active_seat_result and self._active_seat_result.get("classified_positive")),
            "not_jam": self.state != "JAM_BACKOFF",
        }
        self.seat_predicate_trace.append(
            {
                "time_s": round(float(obs.time_s), 6),
                "estimated_progress_m": round(float(sample["estimated_progress_m"]), 8),
                "delta_force_n": round(float(sample["delta_force_n"]), 8),
                "nose_total_n": round(float(sample["nose_total_n"]), 8),
                "signed_lr_touch_n": round(float(sample["signed_lr_touch_n"]), 8),
                "signed_tb_touch_n": round(float(sample["signed_tb_touch_n"]), 8),
                "seat_pin_min_compression": round(float(sample["seat_pin_min_compression"]), 8),
                "seat_pin_spread": round(float(sample["seat_pin_spread"]), 8),
                "key_interlock_margin": round(float(sample["key_interlock_margin"]), 8),
                "progress_derivative_m": round(float(derivative), 8),
                "progress_window_m": round(float(movement), 8),
                **{k: bool(v) for k, v in predicates.items()},
            }
        )
        return bool(all(predicates.values()))

    def _jam_detected(self, obs: V28Observation) -> bool:
        if not self.config.get("jam_backoff", {}).get("enabled", True):
            return False
        if obs.time_s - self._state_enter_time < 0.20:
            return False
        sample = self._safe_sample(obs)
        target = self._target_stage("bridge_nominal_seat_stage") + self._policy_offset()
        advancing = float(target[0]) > float(obs.stage_qpos[0]) + 0.001
        load_rise = sample["delta_compliance_x_m"] > float(self.config.get("jam_backoff", {}).get("min_compliance_x_m", 0.0015)) or sample["delta_force_n"] > float(self.config.get("jam_backoff", {}).get("min_force_n", 25.0))
        return bool(advancing and load_rise)

    def _begin_probe(self, obs: V28Observation, contact: np.ndarray) -> None:
        self._retained_center = getattr(self, "_retained_center", np.zeros(6, dtype=float))
        self._probe_sequence = getattr(self, "_probe_sequence", probe_sequence(self.config, self._axis_priority(obs)))
        self._probe_index = getattr(self, "_probe_index", 0)
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        if self._probe_index >= len(self._probe_sequence) or self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
            return
        axis, scale = self._probe_sequence[self._probe_index]
        delta = stage_delta(axis, scale)
        # Probes are defined around the physically reached stage pose, not the
        # nominal contact target. This keeps the reach proof tied to measured
        # motion rather than a possibly unreached waypoint.
        baseline = np.array(obs.stage_qpos[:6], dtype=float)
        self._probe = {
            "axis": axis,
            "scale": scale,
            "start_time_s": round(float(obs.time_s), 6),
            "center_before": [float(v) for v in self._retained_center],
            "baseline_target": baseline,
            "negative_target": baseline - delta,
            "positive_target": baseline + delta,
            "ctrl_before_negative": [float(v) for v in self._last_ctrl[:6]],
            "windows": {},
            "measured": {},
            "move_start_times": {},
            "reach_counts": {},
        }
        self._probe["measured"]["baseline0_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
        self._window_samples: list[dict[str, Any]] = []
        self._set_state("PROBE_MOVE_NEGATIVE", obs)

    def _probe_step(self, obs: V28Observation) -> tuple[np.ndarray, str]:
        probe = self._probe
        state = self.state
        if state == "PROBE_MOVE_NEGATIVE":
            target = probe["negative_target"]
            baseline = np.array(probe["measured"]["baseline0_qpos"], dtype=float)
            if self._probe_persistent("negative", self._probe_motion_reached(obs, target, baseline, -1.0, str(probe["axis"]), float(probe["scale"]))):
                probe["measured"]["negative_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["negative_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["negative_reached"] = True
                self._window_samples = []
                self._set_state("PROBE_HOLD_NEGATIVE", obs)
            elif self._probe_timed_out(obs):
                probe["measured"]["negative_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["negative_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["negative_reached"] = False
                probe["windows"]["negative"] = robust_aggregate([self._safe_sample(obs)])
                probe["ctrl_before_baseline_1"] = [float(v) for v in self._last_ctrl[:6]]
                self._set_state("PROBE_RETURN_BASELINE_1", obs)
            return target, "move_negative_probe"
        if state == "PROBE_HOLD_NEGATIVE":
            target = probe["negative_target"]
            self._window_samples.append(self._safe_sample(obs))
            if self._hold_done(obs):
                probe["windows"]["negative"] = robust_aggregate(self._window_samples)
                probe["ctrl_before_baseline_1"] = [float(v) for v in self._last_ctrl[:6]]
                self._set_state("PROBE_RETURN_BASELINE_1", obs)
            return target, "hold_negative_probe"
        if state == "PROBE_RETURN_BASELINE_1":
            target = probe["baseline_target"]
            baseline = np.array(probe["measured"]["baseline0_qpos"], dtype=float)
            if self._probe_persistent("baseline1", self._probe_baseline_reached(obs, target, baseline, str(probe["axis"]), float(probe["scale"]))):
                probe["measured"]["baseline1_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["baseline1_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["baseline1_reached"] = True
                self._window_samples = []
                self._set_state("PROBE_HOLD_BASELINE", obs)
            elif self._probe_timed_out(obs):
                probe["measured"]["baseline1_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["baseline1_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["baseline1_reached"] = False
                self._window_samples = []
                self._set_state("PROBE_HOLD_BASELINE", obs)
            return target, "return_baseline_after_negative"
        if state == "PROBE_HOLD_BASELINE":
            target = probe["baseline_target"]
            self._window_samples.append(self._safe_sample(obs))
            if self._hold_done(obs):
                probe["windows"]["baseline"] = robust_aggregate(self._window_samples)
                probe["ctrl_before_positive"] = [float(v) for v in self._last_ctrl[:6]]
                self._set_state("PROBE_MOVE_POSITIVE", obs)
            return target, "hold_baseline_probe"
        if state == "PROBE_MOVE_POSITIVE":
            target = probe["positive_target"]
            baseline = np.array(probe["measured"]["baseline1_qpos"], dtype=float)
            if self._probe_persistent("positive", self._probe_motion_reached(obs, target, baseline, 1.0, str(probe["axis"]), float(probe["scale"]))):
                probe["measured"]["positive_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["positive_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["positive_reached"] = True
                self._window_samples = []
                self._set_state("PROBE_HOLD_POSITIVE", obs)
            elif self._probe_timed_out(obs):
                probe["measured"]["positive_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["positive_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["positive_reached"] = False
                probe["windows"]["positive"] = robust_aggregate([self._safe_sample(obs)])
                probe["ctrl_before_baseline_2"] = [float(v) for v in self._last_ctrl[:6]]
                self._set_state("PROBE_RETURN_BASELINE_2", obs)
            return target, "move_positive_probe"
        if state == "PROBE_HOLD_POSITIVE":
            target = probe["positive_target"]
            self._window_samples.append(self._safe_sample(obs))
            if self._hold_done(obs):
                probe["windows"]["positive"] = robust_aggregate(self._window_samples)
                probe["ctrl_before_baseline_2"] = [float(v) for v in self._last_ctrl[:6]]
                self._set_state("PROBE_RETURN_BASELINE_2", obs)
            return target, "hold_positive_probe"
        if state == "PROBE_RETURN_BASELINE_2":
            target = probe["baseline_target"]
            baseline = np.array(probe["measured"]["baseline1_qpos"], dtype=float)
            if self._probe_persistent("baseline2", self._probe_baseline_reached(obs, target, baseline, str(probe["axis"]), float(probe["scale"]))):
                probe["measured"]["baseline2_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["baseline2_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["baseline2_reached"] = True
                self._set_state("PROBE_SELECT", obs)
            elif self._probe_timed_out(obs):
                probe["measured"]["baseline2_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["baseline2_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                probe["measured"]["baseline2_reached"] = False
                self._set_state("PROBE_SELECT", obs)
            return target, "return_baseline_after_positive"
        self._select_probe(obs)
        if self.state == "JAM_BACKOFF":
            return self._jam_backoff_target.copy(), "jam_backoff_after_probe_stall"
        if self.state == "CENTER_APPLY_AND_VERIFY":
            return self._target_stage("bridge_contact_stage") + np.array(self._pending_candidate["proposed_center"], dtype=float), "apply_and_verify_center_candidate"
        if self.state == "CENTER_ROLLBACK":
            return self._target_stage("bridge_contact_stage") + self._policy_offset(), "rollback_center_candidate"
        if self._probe_index >= len(self._probe_sequence):
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._begin_probe(obs, self._target_stage("bridge_contact_stage"))
        return self._target_stage("bridge_contact_stage") + self._policy_offset(), "select_probe_candidate"

    def _hold_done(self, obs: V28Observation) -> bool:
        return bool(
            obs.time_s - self._state_enter_time >= float(self.config["probe_search"]["hold_time_s"])
            and len(self._window_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _probe_timed_out(self, obs: V28Observation) -> bool:
        return bool(obs.time_s - self._state_enter_time >= float(self.config["probe_search"].get("move_timeout_s", 1.5)))

    def _probe_persistent(self, key: str, condition: bool) -> bool:
        counts = self._probe.setdefault("reach_counts", {})
        counts[key] = int(counts.get(key, 0)) + 1 if condition else 0
        return counts[key] >= 2

    def _finish_unreached_probe(self, obs: V28Observation, reason: str) -> None:
        probe = self._probe
        measured = probe["measured"]
        measured[f"{self.state.lower()}_timeout_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
        row = {
            "simulation_time_s": round(float(obs.time_s), 6),
            "axis": probe["axis"],
            "scale": probe["scale"],
            "retained_center_before": probe["center_before"],
            "negative_target": [float(v) for v in probe["negative_target"]],
            "baseline_target": [float(v) for v in probe["baseline_target"]],
            "positive_target": [float(v) for v in probe["positive_target"]],
            "commanded_targets": {
                "negative": [float(v) for v in probe["negative_target"]],
                "baseline_after_negative": [float(v) for v in probe["baseline_target"]],
                "positive": [float(v) for v in probe["positive_target"]],
                "baseline_after_positive": [float(v) for v in probe["baseline_target"]],
            },
            "ctrl_before_negative": probe.get("ctrl_before_negative"),
            "ctrl_before_baseline_1": probe.get("ctrl_before_baseline_1"),
            "ctrl_before_positive": probe.get("ctrl_before_positive"),
            "ctrl_before_baseline_2": probe.get("ctrl_before_baseline_2"),
            "measured_stage_qpos": measured,
            "negative_sensor_aggregate": probe["windows"].get("negative", {}),
            "baseline_sensor_aggregate": probe["windows"].get("baseline", {}),
            "positive_sensor_aggregate": probe["windows"].get("positive", {}),
            "scores": {"negative": -10.0, "baseline": -10.0, "positive": -10.0},
            "candidate_eligible": {"negative": False, "baseline": False, "positive": False},
            "selected_direction": "baseline",
            "retained_center_after": [float(v) for v in self._retained_center],
            "retained_center_changed": False,
            "improvement_margin": 0.0,
            "force_peak": 0.0,
            "grip_valid": self._grip_ok(obs),
            "physical_probe_commanded": True,
            "physical_probe_reached": False,
            "strict_reach_report": {"status": "FAIL", "reason": reason},
            "rejected_reason": reason,
        }
        self.probe_triplets.append(row)
        self._probe_index += 1
        if self.uses_probe_scores:
            self._consecutive_no_improve_probes += 1
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        if self._probe_index >= len(getattr(self, "_probe_sequence", [])) or self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._advance_after_probe_selection(obs)

    def _select_probe(self, obs: V28Observation) -> None:
        probe = self._probe
        baseline = probe["windows"].get("baseline", {})
        negative = probe["windows"].get("negative", {})
        positive = probe["windows"].get("positive", {})
        scores = {
            "negative": score_candidate(negative, baseline, str(probe["axis"])),
            "baseline": score_candidate(baseline, baseline, str(probe["axis"])),
            "positive": score_candidate(positive, baseline, str(probe["axis"])),
        }
        eligible = {
            "negative": candidate_eligible(negative),
            "baseline": candidate_eligible(baseline),
            "positive": candidate_eligible(positive),
        }
        center_before = np.array(self._retained_center, dtype=float)
        row = self._base_probe_row(obs, probe, negative, baseline, positive, scores, eligible)
        negative_reach = strict_probe_reach_report({**row, "selected_direction": "negative"})
        positive_reach = strict_probe_reach_report({**row, "selected_direction": "positive"})
        row["strict_reach_report"] = {"negative": negative_reach, "positive": positive_reach}
        threshold = float(self.config["probe_search"]["minimum_improvement_margin"])
        tie_margin = float(self.config["probe_search"].get("candidate_tie_margin", threshold * 0.5))
        candidates: list[tuple[str, dict[str, Any], dict[str, Any], float]] = [
            ("negative", negative, negative_reach, -1.0),
            ("positive", positive, positive_reach, 1.0),
        ]
        valid: list[tuple[str, dict[str, Any], dict[str, Any], float]] = []
        for direction, aggregate, reach, sign in candidates:
            opposite = "positive" if direction == "negative" else "negative"
            if (
                reach["status"] == "PASS"
                and eligible[direction]
                and float(aggregate.get("grip_valid_fraction", 0.0)) > 0.8
                and scores[direction] >= scores["baseline"] + threshold
                and scores[direction] >= scores[opposite] + tie_margin
            ):
                valid.append((direction, aggregate, reach, sign))
        if not self.uses_probe_scores or not valid:
            row["selected_direction"] = "baseline"
            row["rejected_reason"] = "no eligible candidate beat measured physical baseline"
            row["physical_probe_reached"] = False
            row["retained_center_after"] = [float(v) for v in center_before]
            row["retained_center_changed"] = False
            row["candidate_verification"] = {"status": "not-run"}
            self.probe_triplets.append(row)
            self.candidate_acceptance_rows.append(row)
            self._probe_index += 1
            self._consecutive_no_improve_probes += int(self.uses_probe_scores)
            self._maybe_jam_or_advance_after_rejection(obs, row)
            return
        selected, aggregate, selected_reach, sign = max(valid, key=lambda item: scores[item[0]])
        beta = float(self.config.get("candidate_acceptance", {}).get("beta", 0.75))
        beta = float(np.clip(beta, 0.5, 1.0))
        proposed = self._clamp_center(center_before + beta * sign * stage_delta(str(probe["axis"]), float(probe["scale"])))
        row["selected_direction"] = selected
        row["physical_probe_reached"] = True
        row["strict_reach_report"] = selected_reach
        row["proposed_center"] = [float(v) for v in proposed]
        row["candidate_beta"] = beta
        row["selected_candidate_grip_fraction"] = float(aggregate.get("grip_valid_fraction", 0.0))
        row["rejected_reason"] = None
        self._pending_candidate = {
            "row": row,
            "old_center": center_before,
            "proposed_center": proposed,
            "baseline_aggregate": baseline,
            "baseline_score": float(scores["baseline"]),
            "axis": str(probe["axis"]),
            "selected_direction": selected,
            "selected_aggregate": aggregate,
            "selected_reach": selected_reach,
            "selected_grip_fraction": float(aggregate.get("grip_valid_fraction", 0.0)),
        }
        self._verification_samples = []
        self._verification_start_time = None
        self._set_state("CENTER_APPLY_AND_VERIFY", obs)

    def _base_probe_row(
        self,
        obs: V28Observation,
        probe: dict[str, Any],
        negative: dict[str, Any],
        baseline: dict[str, Any],
        positive: dict[str, Any],
        scores: dict[str, float],
        eligible: dict[str, bool],
    ) -> dict[str, Any]:
        return {
            "simulation_time_s": round(float(obs.time_s), 6),
            "axis": probe["axis"],
            "scale": probe["scale"],
            "retained_center_before": probe["center_before"],
            "negative_target": [float(v) for v in probe["negative_target"]],
            "baseline_target": [float(v) for v in probe["baseline_target"]],
            "positive_target": [float(v) for v in probe["positive_target"]],
            "commanded_targets": {
                "negative": [float(v) for v in probe["negative_target"]],
                "baseline_after_negative": [float(v) for v in probe["baseline_target"]],
                "positive": [float(v) for v in probe["positive_target"]],
                "baseline_after_positive": [float(v) for v in probe["baseline_target"]],
            },
            "ctrl_before_negative": probe.get("ctrl_before_negative"),
            "ctrl_before_baseline_1": probe.get("ctrl_before_baseline_1"),
            "ctrl_before_positive": probe.get("ctrl_before_positive"),
            "ctrl_before_baseline_2": probe.get("ctrl_before_baseline_2"),
            "measured_stage_qpos": probe["measured"],
            "negative_sensor_aggregate": negative,
            "baseline_sensor_aggregate": baseline,
            "positive_sensor_aggregate": positive,
            "scores": {key: round(float(value), 8) for key, value in scores.items()},
            "candidate_eligible": eligible,
            "selected_direction": "baseline",
            "retained_center_after": [float(v) for v in self._retained_center],
            "improvement_margin": round(float(max(scores["negative"], scores["positive"]) - scores["baseline"]), 8),
            "force_peak": max(
                negative.get("force_peak_n", {}).get("max", 0.0),
                baseline.get("force_peak_n", {}).get("max", 0.0),
                positive.get("force_peak_n", {}).get("max", 0.0),
            ),
            "grip_valid": min(
                negative.get("grip_valid_fraction", 0.0),
                baseline.get("grip_valid_fraction", 0.0),
                positive.get("grip_valid_fraction", 0.0),
            ) >= 0.99,
            "physical_probe_commanded": True,
            "physical_probe_reached": False,
            "rejected_reason": None,
        }

    def _candidate_verification_done(self, obs: V28Observation) -> bool:
        return bool(
            self._verification_start_time is not None
            and obs.time_s - self._verification_start_time >= float(self.config.get("candidate_acceptance", {}).get("verification_hold_s", self.config["probe_search"]["hold_time_s"]))
            and len(self._verification_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _finish_candidate_verification(self, obs: V28Observation) -> None:
        pending = self._pending_candidate
        if pending is None:
            self._set_state("AXIAL_INSERT", obs)
            return
        verification = robust_aggregate(self._verification_samples)
        axis = str(pending["axis"])
        verification_score = score_candidate(verification, pending["baseline_aggregate"], axis)
        retention_margin = float(self.config.get("candidate_acceptance", {}).get("retention_margin", self.config["probe_search"]["minimum_improvement_margin"]))
        commit = bool(
            verification_score >= float(pending["baseline_score"]) + retention_margin
            and candidate_eligible(verification)
            and float(verification.get("grip_valid_fraction", 0.0)) > 0.8
        )
        row = dict(pending["row"])
        row["candidate_verification"] = {
            "status": "PASS" if commit else "FAIL",
            "verification_score": round(float(verification_score), 8),
            "baseline_score": round(float(pending["baseline_score"]), 8),
            "retention_margin": retention_margin,
            "aggregate": verification,
        }
        old_center = np.array(pending["old_center"], dtype=float)
        proposed = np.array(pending["proposed_center"], dtype=float)
        if commit:
            self._retained_center = proposed
            self._last_correction_tick = self._control_tick
            self._consecutive_no_improve_probes = 0
            policy_update = self._policy.update_from_probe(
                axis=axis,
                scale=float(row["scale"]),
                scores={key: float(value) for key, value in row["scores"].items()},
                negative_reached=row["selected_direction"] == "negative",
                positive_reached=row["selected_direction"] == "positive",
                grip_valid_fraction=float(row.get("selected_candidate_grip_fraction", 0.0)),
                contact_stability=max(
                    float(verification.get("nose_total_n", {}).get("median", 0.0)),
                    float(verification.get("delta_torque_nm", {}).get("median", 0.0)),
                ),
                config=self.config,
            ) if self.uses_probe_scores else None
            if policy_update is not None:
                self.policy_updates.append(policy_update)
            row["policy_update"] = policy_update
            row["commit"] = True
            row["rollback"] = False
            row["rejected_reason"] = None
        else:
            self._retained_center = old_center
            self._consecutive_no_improve_probes += int(self.uses_probe_scores)
            row["policy_update"] = None
            row["commit"] = False
            row["rollback"] = True
            row["rejected_reason"] = "verification_score_failed_to_retain_candidate"
        row["policy_state"] = {
            "axis_weights": {axis_name: round(float(value), 8) for axis_name, value in self._policy.axis_weights.items()},
            "axis_confidence": {axis_name: round(float(value), 8) for axis_name, value in self._policy.axis_confidence.items()},
            "contact_stability_score": round(float(self._policy.contact_stability_score), 8),
            "exploration_variance": round(float(self._policy.exploration_variance), 8),
            "jam_penalty_map": {axis_name: round(float(value), 8) for axis_name, value in self._policy.jam_penalty_map.items()},
        }
        row["retained_center_after"] = [float(v) for v in self._retained_center]
        row["retained_center_changed"] = bool(commit and np.linalg.norm(self._retained_center - old_center) > 1e-8)
        self.probe_triplets.append(row)
        self.candidate_acceptance_rows.append(row)
        self._probe_index += 1
        self._pending_candidate = None
        self._verification_samples = []
        self._verification_start_time = None
        if commit:
            self._advance_after_probe_selection(obs)
        else:
            self._set_state("CENTER_ROLLBACK", obs)

    def _maybe_jam_or_advance_after_rejection(self, obs: V28Observation, row: dict[str, Any]) -> None:
        threshold = float(self.config["probe_search"]["minimum_improvement_margin"])
        epsilon = float(self.config.get("jam_backoff", {}).get("score_epsilon", threshold))
        if self.uses_probe_scores and self._consecutive_no_improve_probes >= 2 and float(row.get("improvement_margin", 0.0)) < epsilon and self._jam_retry_count < 2:
            self._start_probe_jam_backoff(obs)
            row["rejected_reason"] = "two_consecutive_probe_score_stalls_triggered_jam_backoff"
        else:
            self._advance_after_probe_selection(obs)

    def _advance_after_probe_selection(self, obs: V28Observation) -> None:
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        if self._probe_index >= len(getattr(self, "_probe_sequence", [])) or self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._begin_probe(obs, self._target_stage("bridge_contact_stage"))

    def _start_active_seat_verification(self, obs: V28Observation, seat_target: np.ndarray) -> None:
        self._active_seat_reference = np.array(seat_target, dtype=float)
        self._active_seat_start_time = None
        self._active_seat_samples = {key: [] for key in ("baseline", "roll_neg", "roll_return_1", "roll_pos", "roll_return_2", "yaw_neg", "yaw_return_1", "yaw_pos", "yaw_return_2")}
        self._active_seat_result = None
        self._set_state("SEAT_VERIFY_BASELINE", obs)

    def _active_cfg(self) -> dict[str, Any]:
        return self.config.get("active_seat_verification", {})

    def _active_target(self, state: str) -> np.ndarray:
        ref = self._active_seat_reference.copy() if self._active_seat_reference is not None else self._target_stage("bridge_nominal_seat_stage") + self._policy_offset()
        cfg = self._active_cfg()
        roll = np.deg2rad(float(cfg.get("roll_excitation_deg", 0.35)))
        yaw = np.deg2rad(float(cfg.get("yaw_excitation_deg", 0.35)))
        if state == "SEAT_VERIFY_ROLL_NEG":
            ref[3] -= roll
        elif state == "SEAT_VERIFY_ROLL_POS":
            ref[3] += roll
        elif state == "SEAT_VERIFY_YAW_NEG":
            ref[5] -= yaw
        elif state == "SEAT_VERIFY_YAW_POS":
            ref[5] += yaw
        return ref

    def _active_motion_reached(self, obs: V28Observation, state: str) -> bool:
        if self._active_seat_reference is None:
            return False
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        cfg = self._active_cfg()
        if state in {"SEAT_VERIFY_ROLL_NEG", "SEAT_VERIFY_ROLL_POS"}:
            idx = 3
            amp = np.deg2rad(float(cfg.get("roll_excitation_deg", 0.35)))
            sign = -1.0 if state.endswith("NEG") else 1.0
            motion = float(qpos[idx] - self._active_seat_reference[idx])
            return bool(sign * motion >= 0.8 * amp and np.max(np.abs(qvel)) <= 0.035)
        if state in {"SEAT_VERIFY_YAW_NEG", "SEAT_VERIFY_YAW_POS"}:
            idx = 5
            amp = np.deg2rad(float(cfg.get("yaw_excitation_deg", 0.35)))
            sign = -1.0 if state.endswith("NEG") else 1.0
            motion = float(qpos[idx] - self._active_seat_reference[idx])
            return bool(sign * motion >= 0.8 * amp and np.max(np.abs(qvel)) <= 0.035)
        residual = np.abs(qpos - self._active_seat_reference)
        return bool(np.max(residual[:3]) <= 0.0015 and np.max(residual[3:]) <= np.deg2rad(0.12) and np.max(np.abs(qvel)) <= 0.035)

    def _active_collect_until_done(self, obs: V28Observation, key: str) -> bool:
        if self._active_seat_start_time is None:
            self._active_seat_start_time = obs.time_s
            self._active_seat_samples[key] = []
        self._active_seat_samples[key].append(self._safe_sample(obs))
        hold_s = float(self._active_cfg().get("hold_s", 0.12))
        min_samples = int(self._active_cfg().get("minimum_samples", 5))
        return bool(obs.time_s - self._active_seat_start_time >= hold_s and len(self._active_seat_samples[key]) >= min_samples)

    def _active_transition(self, state: str, obs: V28Observation) -> None:
        self._active_seat_start_time = None
        self._set_state(state, obs)

    def _active_seat_step(self, obs: V28Observation) -> tuple[np.ndarray, str]:
        state = self.state
        target = self._active_target(state)
        if state == "SEAT_VERIFY_CLASSIFY":
            result = self._classify_active_seat(obs)
            self._active_seat_result = result
            self.active_seat_diagnostics.append(result)
            if result["classified_positive"]:
                self._set_state("SEAT_MONITOR", obs)
                self._seat_persistence_s = 0.0
                return self._active_target("SEAT_VERIFY_BASELINE"), "active_seat_verification_positive"
            if result.get("rotational_residual") and self._terminal_verification_recoveries < 2:
                self._terminal_verification_recoveries += 1
                self._probe_sequence = probe_sequence(self.config, ("roll", "yaw", "Y", "Z", "pitch"))
                self._probe_index = 0
                self._begin_probe(obs, self._target_stage("bridge_contact_stage"))
                return self._target_stage("bridge_contact_stage") + self._policy_offset(), "active_seat_rotational_residual_retry_probe"
            self._set_state("ATTEMPT_FINISHED", obs)
            return self._active_target("SEAT_VERIFY_BASELINE"), "active_seat_ambiguous_no_claim"

        key_map = {
            "SEAT_VERIFY_BASELINE": ("baseline", "SEAT_VERIFY_ROLL_NEG"),
            "SEAT_VERIFY_ROLL_NEG": ("roll_neg", "SEAT_VERIFY_ROLL_RETURN_1"),
            "SEAT_VERIFY_ROLL_RETURN_1": ("roll_return_1", "SEAT_VERIFY_ROLL_POS"),
            "SEAT_VERIFY_ROLL_POS": ("roll_pos", "SEAT_VERIFY_ROLL_RETURN_2"),
            "SEAT_VERIFY_ROLL_RETURN_2": ("roll_return_2", "SEAT_VERIFY_YAW_NEG"),
            "SEAT_VERIFY_YAW_NEG": ("yaw_neg", "SEAT_VERIFY_YAW_RETURN_1"),
            "SEAT_VERIFY_YAW_RETURN_1": ("yaw_return_1", "SEAT_VERIFY_YAW_POS"),
            "SEAT_VERIFY_YAW_POS": ("yaw_pos", "SEAT_VERIFY_YAW_RETURN_2"),
            "SEAT_VERIFY_YAW_RETURN_2": ("yaw_return_2", "SEAT_VERIFY_CLASSIFY"),
        }
        sample_key, next_state = key_map[state]
        if self._active_motion_reached(obs, state) and self._active_collect_until_done(obs, sample_key):
            self._active_transition(next_state, obs)
            return target, f"{sample_key}_sampled"
        return target, f"{sample_key}_target"

    def _classify_active_seat(self, obs: V28Observation) -> dict[str, Any]:
        aggregates = {key: robust_aggregate(samples) for key, samples in self._active_seat_samples.items()}
        baseline = aggregates.get("baseline", {})
        progress = float(baseline.get("estimated_progress_m", {}).get("median", self._estimated_progress_m(obs)))
        grip = float(baseline.get("grip_valid_fraction", 0.0))
        force_max = max(float(agg.get("force_peak_n", {}).get("max", 0.0)) for agg in aggregates.values() if agg)
        interlock_fraction = float(baseline.get("interlock_valid_fraction", 0.0))
        pin_min = float(baseline.get("seat_pin_min_compression", {}).get("median", 0.0))
        pin_spread = float(baseline.get("seat_pin_spread", {}).get("median", 1.0))
        lr_diff = float(baseline.get("seat_pin_left_right_diff", {}).get("median", 1.0))
        ul_diff = float(baseline.get("seat_pin_upper_lower_diff", {}).get("median", 1.0))
        key_margin = float(baseline.get("key_interlock_margin", {}).get("median", 0.0))
        return_ok = all(
            float(aggregates.get(key, {}).get("interlock_valid_fraction", 0.0)) > 0.0
            for key in ("roll_return_1", "roll_return_2", "yaw_return_1", "yaw_return_2")
        )
        classified = bool(
            interlock_fraction >= 0.8
            and progress >= float(self.config["seat_monitor"]["estimated_progress_threshold_m"])
            and grip > 0.8
            and force_max <= float(self.config.get("physical_interlock", {}).get("max_force_n", 18.0))
            and return_ok
        )
        return {
            "time_s": round(float(obs.time_s), 6),
            "classified_positive": classified,
            "rotational_residual": bool(abs(lr_diff) > float(self.config.get("physical_interlock", {}).get("max_left_right_diff", 0.30)) or abs(ul_diff) > float(self.config.get("physical_interlock", {}).get("max_upper_lower_diff", 0.30))),
            "interlock_valid_fraction": round(interlock_fraction, 8),
            "seat_pin_min_compression": round(pin_min, 8),
            "seat_pin_spread": round(pin_spread, 8),
            "seat_pin_left_right_diff": round(lr_diff, 8),
            "seat_pin_upper_lower_diff": round(ul_diff, 8),
            "key_interlock_margin": round(key_margin, 8),
            "estimated_progress_m": round(progress, 8),
            "grip_valid_fraction": round(grip, 8),
            "force_max_n": round(force_max, 8),
            "return_to_baseline": "PASS" if return_ok else "FAIL",
            "aggregates": aggregates,
        }

    def _start_axial_diagnostic(self, obs: V28Observation, contact: np.ndarray) -> None:
        self._axial_diagnostic_reference = np.array(obs.stage_qpos[:6], dtype=float)
        if np.linalg.norm(self._axial_diagnostic_reference - contact) > 0.006:
            self._axial_diagnostic_reference = contact.copy()
        amplitude = float(self.config.get("axial_diagnostic", {}).get("x_dither_m", 0.0005))
        self._axial_diagnostic_target = self._axial_diagnostic_reference.copy()
        self._axial_diagnostic_target[0] += amplitude
        self._axial_diagnostic_samples = []
        self._axial_diagnostic_used = True
        self._set_state("AXIAL_DIAGNOSTIC_LOAD", obs)

    def _finish_axial_diagnostic(self, obs: V28Observation) -> bool:
        aggregate = robust_aggregate(self._axial_diagnostic_samples)
        cfg = self.config.get("axial_diagnostic", {})
        progress = float(aggregate.get("estimated_progress_m", {}).get("max", 0.0)) - float(aggregate.get("estimated_progress_m", {}).get("median", 0.0))
        force = float(aggregate.get("force_peak_n", {}).get("max", 0.0))
        contact = float(aggregate.get("nose_total_n", {}).get("median", 0.0))
        grip = float(aggregate.get("grip_valid_fraction", 0.0))
        passed = bool(
            grip > 0.8
            and force <= float(cfg.get("max_force_n", 12.0))
            and contact >= float(self.config["contact"]["nose_noise_n"])
        )
        self.axial_diagnostic_events.append(
            {
                "time_s": round(float(obs.time_s), 6),
                "x_dither_m": float(cfg.get("x_dither_m", 0.0005)),
                "sample_count": int(aggregate.get("sample_count", 0)),
                "force_peak_n": round(force, 8),
                "nose_total_median_n": round(contact, 8),
                "progress_response_m": round(progress, 8),
                "grip_valid_fraction": round(grip, 8),
                "status": "PASS" if passed else "FAIL",
            }
        )
        return passed

    def _start_probe_jam_backoff(self, obs: V28Observation) -> None:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        self._jam_backoff_target = current.copy()
        self._jam_backoff_target[0] -= 0.0015
        self._jam_retry_count += 1
        policy_reset = self._policy.apply_jam_penalty(self.config) if self.uses_probe_scores else None
        if policy_reset is not None:
            self.policy_updates.append({"jam_policy_reset": policy_reset, "time_s": round(float(obs.time_s), 6)})
        self._jam_resume_probe_index = min(self._probe_index + 1, len(getattr(self, "_probe_sequence", [])))
        self._set_state("JAM_BACKOFF", obs)

    def _start_axial_jam_backoff(self, obs: V28Observation) -> None:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        self._jam_backoff_target = current.copy()
        self._jam_backoff_target[0] -= 0.0015
        self._jam_retry_count += 1
        policy_reset = self._policy.apply_jam_penalty(self.config) if self.uses_probe_scores else None
        if policy_reset is not None:
            self.policy_updates.append({"jam_policy_reset": policy_reset, "time_s": round(float(obs.time_s), 6)})
        self._jam_resume_probe_index = min(getattr(self, "_probe_index", 0), len(getattr(self, "_probe_sequence", [])))
        self._set_state("JAM_BACKOFF", obs)


class V28OpenLoopInsertionBaseline(V28BaseController):
    controller_name = v28_names.OPEN_LOOP


class V28SensorBlindProbeAblation(V28BaseController):
    controller_name = v28_names.SENSOR_BLIND_ABLATION
    executes_probe_motion = True
    uses_probe_scores = False
    max_probe_triplets = 1


class V28PhysicalProbeController(V28BaseController):
    controller_name = v28_names.TACTILE_PROBE
    executes_probe_motion = True
    uses_probe_scores = True
