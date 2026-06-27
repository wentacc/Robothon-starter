from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from . import v38_names
from .bridge_grip_supervisor import BridgeGripSupervisor
from .grasp_controller import RateLimiter
from .v38_observation import V38Observation
from .v38_probe import candidate_eligible, probe_sequence, robust_aggregate, score_candidate, stage_delta, strict_probe_reach_report
from .v23_policy import PolicyState
from .v38_interlock import combined_interlock_decision


@dataclass(frozen=True)
class V38Command:
    ctrl: np.ndarray
    state: str
    reason: str


class V38BaseController:
    controller_name = "V38BaseController"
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
        self.axis_decision_rows: list[dict[str, Any]] = []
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
        self._terminal_interlock_recovery_count = 0
        self._terminal_interlock: dict[str, Any] | None = None
        self._terminal_interlock_samples: list[dict[str, Any]] = []
        self.interlock_recovery_rows: list[dict[str, Any]] = []
        self._retained_center = np.zeros(6, dtype=float)
        self._policy = PolicyState()
        self.policy_updates: list[dict[str, Any]] = []

    def initial_ctrl(self) -> np.ndarray:
        return self._last_ctrl.copy()

    def _set_state(self, state: str, obs: V38Observation, reason: str = "") -> None:
        if state != self.state:
            self.state = state
            self._state_enter_time = obs.time_s
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.bridge_config["controller"][key], dtype=float)

    def _stage_converged(self, obs: V38Observation, target: np.ndarray, tol: float = 0.003) -> bool:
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

    def _probe_motion_reached(self, obs: V38Observation, target: np.ndarray, baseline: np.ndarray, direction: float, axis: str, scale: float) -> bool:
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

    def _probe_baseline_reached(self, obs: V38Observation, target: np.ndarray, baseline: np.ndarray, axis: str, scale: float) -> bool:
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

    def _active_fingers(self, obs: V38Observation) -> int:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return sum(1 for digit, value in obs.fingertip_touch.items() if float(value) >= float(thresholds[digit]))

    def _grip_ok(self, obs: V38Observation) -> bool:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return self._active_fingers(obs) >= 4 and float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])

    def _apply_grip(self, ctrl: np.ndarray, obs: V38Observation) -> None:
        if self.state in v38_names.TERMINAL_STATES:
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

    def _capture_contact_baseline(self, obs: V38Observation) -> None:
        self._contact_baseline = {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": dict(obs.nose_touch),
            "seat": dict(obs.seat_touch),
        }

    def _latch_contact_reference(self, obs: V38Observation) -> None:
        if self._contact_stage_qpos is None:
            self._contact_stage_qpos = np.array(obs.stage_qpos[:6], dtype=float)
            self._contact_compliance_qpos = np.array(obs.compliance_qpos[:6], dtype=float)

    def _estimated_progress_m(self, obs: V38Observation) -> float:
        if self._contact_stage_qpos is None or self._contact_compliance_qpos is None:
            return 0.0
        offset = float(self.config.get("progress_estimator", {}).get("contact_depth_offset_m", 0.0))
        stage_delta_x = float(obs.stage_qpos[0]) - float(self._contact_stage_qpos[0])
        compliance_delta_x = float(obs.compliance_qpos[0]) - float(self._contact_compliance_qpos[0])
        return max(0.0, offset + stage_delta_x + compliance_delta_x)

    def _safe_sample(self, obs: V38Observation) -> dict[str, Any]:
        baseline = self._contact_baseline or {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": {},
        }
        force_delta = float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - baseline["wrist_force"]))
        torque_delta = float(np.linalg.norm(np.array(obs.wrist_torque, dtype=float) - baseline["wrist_torque"]))
        compliance_delta = np.array(obs.compliance_qpos[:6], dtype=float) - baseline["compliance"]
        nose = {key: float(obs.nose_touch.get(key, 0.0)) for key in v38_names.NOSE_CHANNELS}
        seat = {key: float(obs.seat_touch.get(key, 0.0)) for key in v38_names.SEAT_CHANNELS}
        pin_comp = {key: float(obs.seat_pin_compression.get(key, 0.0)) for key in v38_names.PIN_CHANNELS}
        pin_touch = {key: float(obs.seat_pin_touch.get(key, 0.0)) for key in v38_names.PIN_CHANNELS}
        pin_pos = {key: float(obs.seat_pin_pos.get(key, 0.0)) for key in v38_names.PIN_CHANNELS}
        pin_vel = {key: float(obs.seat_pin_vel.get(key, 0.0)) for key in v38_names.PIN_CHANNELS}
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
        seat_change = sum(abs(seat[key] - float(seat_baseline.get(key, 0.0))) for key in v38_names.SEAT_CHANNELS)
        asym = 0.0
        if total > 1e-9:
            asym = (abs(nose["left"] - nose["right"]) + abs(nose["top"] - nose["bottom"])) / total
        progress = self._estimated_progress_m(obs)
        interlock = combined_interlock_decision(
            {"pos": pin_pos, "vel": pin_vel, "touch": pin_touch},
            depth_estimate_m=progress,
            grip_valid=self._grip_ok(obs),
            force_safe=force_delta <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0)),
            config=self.config,
        )
        return {
            "estimated_progress_m": progress,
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
            "combined_interlock": interlock,
            "combined_interlock_predicates": interlock["predicates"],
            "combined_interlock_residuals": interlock["residuals"],
            "interlock_valid": bool(interlock["valid"]),
            "four_seat_valid": bool(interlock["four_seat_valid"]),
            "key_valid": bool(interlock["key_valid"]),
            "depth_valid": bool(interlock["depth_valid"]),
            "signed_lr_touch_n": nose["left"] - nose["right"],
            "signed_tb_touch_n": nose["top"] - nose["bottom"],
            "grip_valid": self._grip_ok(obs),
            "stage_qpos": [float(v) for v in obs.stage_qpos[:6]],
            "stage_qvel": [float(v) for v in obs.stage_qvel[:6]],
        }

    def _centered_contact_ok(self, obs: V38Observation) -> bool:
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

    def _contact_evidence_count(self, obs: V38Observation) -> int:
        sample = self._safe_sample(obs)
        cfg = self.config["contact"]
        return (
            int(sample["nose_total_n"] > float(cfg["nose_noise_n"]))
            + int(sample["delta_force_n"] > float(cfg["delta_force_n"]))
            + int(sample["delta_torque_nm"] > float(cfg["delta_torque_nm"]))
            + int(sample["delta_compliance_x_m"] > float(cfg["delta_compliance_x_m"]))
            + int(sample["delta_compliance_yz_m"] > float(cfg["delta_compliance_yz_m"]))
        )

    def _physical_contact_confirmed(self, obs: V38Observation) -> bool:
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

    def _axis_priority(self, obs: V38Observation) -> tuple[str, ...]:
        sample = self._safe_sample(obs)
        interlock_residuals = sample.get("combined_interlock_residuals", {})
        pin_comp = sample.get("seat_pin_compression", {})
        upper_left = float(pin_comp.get("upper_left", 0.0))
        upper_right = float(pin_comp.get("upper_right", 0.0))
        lower_left = float(pin_comp.get("lower_left", 0.0))
        lower_right = float(pin_comp.get("lower_right", 0.0))
        diagonal = (upper_left + lower_right) - (upper_right + lower_left)
        missing_left = max(float(interlock_residuals.get("missing_upper_left", 0.0)), 0.0) + max(float(interlock_residuals.get("missing_lower_left", 0.0)), 0.0)
        missing_right = max(float(interlock_residuals.get("missing_upper_right", 0.0)), 0.0) + max(float(interlock_residuals.get("missing_lower_right", 0.0)), 0.0)
        missing_upper = max(float(interlock_residuals.get("missing_upper_left", 0.0)), 0.0) + max(float(interlock_residuals.get("missing_upper_right", 0.0)), 0.0)
        missing_lower = max(float(interlock_residuals.get("missing_lower_left", 0.0)), 0.0) + max(float(interlock_residuals.get("missing_lower_right", 0.0)), 0.0)
        residuals = {
            "Y": 1.5 * abs(missing_left - missing_right) + abs(float(sample["seat_pin_left_right_diff"])) + abs(float(sample["signed_lr_touch_n"])) + 80.0 * abs(float(sample["delta_compliance_y_m"])) + 0.25 * abs(float(sample["delta_torque_z_nm"])),
            "Z": 1.5 * abs(missing_upper - missing_lower) + abs(float(sample["seat_pin_upper_lower_diff"])) + abs(float(sample["signed_tb_touch_n"])) + 80.0 * abs(float(sample["delta_compliance_z_m"])) + 0.25 * abs(float(sample["delta_torque_y_nm"])),
            "roll": abs(diagonal) + max(-float(interlock_residuals.get("key_margin", 0.0)), 0.0) + 0.35 * abs(float(sample["delta_torque_x_nm"])) + 0.05 * float(sample["nose_touch"].get("key", 0.0)),
            "pitch": abs(float(sample["seat_pin_upper_lower_diff"])) + 0.35 * abs(float(sample["delta_torque_y_nm"])) + 0.10 * abs(float(sample["signed_tb_touch_n"])),
            "yaw": abs(float(sample["seat_pin_left_right_diff"])) + max(-float(interlock_residuals.get("key_margin", 0.0)), 0.0) + 0.35 * abs(float(sample["delta_torque_z_nm"])) + 0.10 * abs(float(sample["signed_lr_touch_n"])) + 0.05 * float(sample["nose_touch"].get("key", 0.0)),
        }
        ordered = tuple(axis for axis, _ in sorted(residuals.items(), key=lambda item: item[1], reverse=True))
        self.axis_decision_rows.append(
            {
                "time_s": round(float(obs.time_s), 6),
                "residual_vector": {axis: round(float(value), 8) for axis, value in residuals.items()},
                "selected_axis": ordered[0] if ordered else None,
                "selected_scale": None,
                "reason": "interlock_residual_priority",
                "pin_margins": {key: round(float(value), 8) for key, value in interlock_residuals.items() if key.startswith("missing_") or key.endswith("_margin")},
                "key_margin": round(float(interlock_residuals.get("key_margin", 0.0)), 8),
                "previous_correction_center": [float(v) for v in getattr(self, "_retained_center", np.zeros(6, dtype=float))],
            }
        )
        self.axis_decision_rows = self.axis_decision_rows[-200:]
        return ordered

    def step(self, obs: V38Observation) -> V38Command:
        self._control_tick += 1
        ctrl = self._last_ctrl.copy()
        target = np.array(ctrl[:6], dtype=float)
        preinsert = self._target_stage("bridge_preinsert_stage")
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        reason = "hold"
        if self.uses_probe_scores and self.state not in {"GRASP_HANDOFF", "HANDOFF_VERIFY", "PREINSERT_TRANSIT", "PREINSERT_VERIFY"} and self.state not in v38_names.TERMINAL_STATES:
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
                if self.controller_name == v38_names.TACTILE_PROBE:
                    self._set_state("PHYSICAL_INTERLOCK_VERIFY", obs)
                    self._seat_persistence_s = 0.0
                    reason = "seat_target_reached_begin_physical_interlock_verify"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "neutral_attempt_finished_no_tactile_seat_claim"
        elif self.state == "PHYSICAL_INTERLOCK_VERIFY":
            target = seat + self._policy_offset()
            if self._seat_evidence_ok(obs):
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config.get("contact_cloud_pins", {}).get("persistence_s", self.config["seat_monitor"]["continuous_s"])):
                self._set_state("SEAT_CONFIRMED", obs)
                reason = "continuous_physical_pin_interlock"
            elif obs.time_s - self._state_enter_time >= 0.85:
                if self._terminal_recovery_available():
                    self._start_terminal_interlock_recovery(obs, seat)
                    reason = "physical_interlock_timeout_start_terminal_recovery"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "physical_interlock_timeout_recovery_budget_exhausted"
        elif self.state == "TERMINAL_INTERLOCK_RECOVERY_UNLOAD":
            target = np.array(self._terminal_interlock["unload_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.10) or obs.time_s - self._state_enter_time >= 0.35:
                self._terminal_interlock["initial_unload_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._terminal_interlock["initial_unload_reached"] = self._stage_converged(obs, target, tol=0.0012)
                self._set_state("TERMINAL_INTERLOCK_SELECT_AXIS", obs)
                reason = "terminal_recovery_unloaded"
        elif self.state == "TERMINAL_INTERLOCK_SELECT_AXIS":
            self._prepare_terminal_interlock_triplet(obs)
            target = np.array(self._terminal_interlock["baseline_unload_target"], dtype=float)
            self._set_state("TERMINAL_INTERLOCK_PROBE_BASELINE", obs)
            reason = "terminal_recovery_axis_selected"
        elif self.state == "TERMINAL_INTERLOCK_PROBE_BASELINE":
            target, reason = self._terminal_candidate_step(obs, "baseline", "TERMINAL_INTERLOCK_PROBE_NEG")
        elif self.state == "TERMINAL_INTERLOCK_PROBE_NEG":
            target, reason = self._terminal_candidate_step(obs, "negative", "TERMINAL_INTERLOCK_PROBE_POS")
        elif self.state == "TERMINAL_INTERLOCK_PROBE_POS":
            target, reason = self._terminal_candidate_step(obs, "positive", "TERMINAL_INTERLOCK_APPLY")
        elif self.state == "TERMINAL_INTERLOCK_APPLY":
            target = self._terminal_interlock_apply_target(obs)
            reason = "terminal_recovery_apply_candidate"
        elif self.state == "TERMINAL_INTERLOCK_REINSERT":
            target = seat + self._policy_offset()
            if self._stage_converged(obs, target, tol=0.0015):
                self._set_state("TERMINAL_INTERLOCK_VERIFY", obs)
                self._seat_persistence_s = 0.0
                reason = "terminal_recovery_reinserted_verify_interlock"
        elif self.state == "TERMINAL_INTERLOCK_VERIFY":
            target = seat + self._policy_offset()
            if self._seat_evidence_ok(obs):
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config.get("contact_cloud_pins", {}).get("persistence_s", self.config["seat_monitor"]["continuous_s"])):
                self._set_state("SEAT_CONFIRMED", obs)
                reason = "terminal_recovery_verified_physical_interlock"
            elif obs.time_s - self._state_enter_time >= 0.85:
                if self._terminal_recovery_available():
                    self._start_terminal_interlock_recovery(obs, seat)
                    reason = "terminal_verify_timeout_start_next_recovery"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "terminal_verify_timeout_recovery_budget_exhausted"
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
                if self.controller_name == v38_names.TACTILE_PROBE:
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
        return V38Command(ctrl=ctrl, state=self.state, reason=reason)

    def _terminal_recovery_config(self) -> dict[str, Any]:
        return dict(self.config.get("terminal_interlock_recovery", {}))

    def _terminal_recovery_available(self) -> bool:
        cfg = self._terminal_recovery_config()
        return bool(
            cfg.get("enabled", True)
            and self.controller_name == v38_names.TACTILE_PROBE
            and self._terminal_interlock_recovery_count < int(cfg.get("max_cycles", 4))
        )

    def _terminal_pin_summary(self, sample: dict[str, Any]) -> dict[str, float]:
        pin = sample.get("seat_pin_compression", {})
        ul = float(pin.get("upper_left", 0.0))
        ur = float(pin.get("upper_right", 0.0))
        ll = float(pin.get("lower_left", 0.0))
        lr = float(pin.get("lower_right", 0.0))
        left_avg = 0.5 * (ul + ll)
        right_avg = 0.5 * (ur + lr)
        upper_avg = 0.5 * (ul + ur)
        lower_avg = 0.5 * (ll + lr)
        diagonal = (ul + lr) - (ur + ll)
        residuals = sample.get("combined_interlock_residuals", {})
        return {
            "upper_left": ul,
            "upper_right": ur,
            "lower_left": ll,
            "lower_right": lr,
            "left_avg": left_avg,
            "right_avg": right_avg,
            "upper_avg": upper_avg,
            "lower_avg": lower_avg,
            "diagonal_imbalance": diagonal,
            "missing_upper_left": float(residuals.get("missing_upper_left", 0.0)),
            "missing_upper_right": float(residuals.get("missing_upper_right", 0.0)),
            "missing_lower_left": float(residuals.get("missing_lower_left", 0.0)),
            "missing_lower_right": float(residuals.get("missing_lower_right", 0.0)),
            "key_margin": float(residuals.get("key_margin", 0.0)),
            "min_seat_margin": float(residuals.get("min_seat_margin", 0.0)),
            "spread_margin": float(residuals.get("spread_margin", 0.0)),
            "left_right_diff": left_avg - right_avg,
            "upper_lower_diff": upper_avg - lower_avg,
        }

    def _terminal_axis_from_residuals(self, obs: V38Observation) -> tuple[str, str, dict[str, float]]:
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        missing_left = max(summary["missing_upper_left"], 0.0) + max(summary["missing_lower_left"], 0.0)
        missing_right = max(summary["missing_upper_right"], 0.0) + max(summary["missing_lower_right"], 0.0)
        missing_upper = max(summary["missing_upper_left"], 0.0) + max(summary["missing_upper_right"], 0.0)
        missing_lower = max(summary["missing_lower_left"], 0.0) + max(summary["missing_lower_right"], 0.0)
        all_low = all(summary[key] > 0.0 for key in ("missing_upper_left", "missing_upper_right", "missing_lower_left", "missing_lower_right"))
        diagonal_missing = (
            summary["missing_upper_left"] > 0.0 and summary["missing_lower_right"] > 0.0
        ) or (
            summary["missing_upper_right"] > 0.0 and summary["missing_lower_left"] > 0.0
        )
        scores = {
            "Y": abs(missing_left - missing_right) + abs(summary["left_right_diff"]),
            "Z": abs(missing_upper - missing_lower) + abs(summary["upper_lower_diff"]),
            "roll": abs(summary["diagonal_imbalance"]) + max(-summary["key_margin"], 0.0),
            "pitch": abs(summary["upper_lower_diff"]) + 0.5 * max(-summary["min_seat_margin"], 0.0),
            "yaw": abs(summary["left_right_diff"]) + 0.75 * max(-summary["key_margin"], 0.0),
        }
        reason = "largest_normalized_interlock_residual"
        if all_low:
            scores["Y"] *= 0.25
            scores["Z"] *= 0.25
            scores["roll"] *= 0.25
            scores["pitch"] *= 0.25
            scores["yaw"] *= 0.25
            reason = "all_four_seat_pins_low_try_axial_reinsert_before_lateral"
        elif sample.get("four_seat_valid") and not sample.get("key_valid"):
            scores["roll"] += 1.0
            scores["yaw"] += 0.75
            reason = "four_seat_valid_key_missing_prioritize_roll_yaw"
        elif diagonal_missing:
            scores["roll"] += 0.75
            reason = "diagonal_missing_pins_prioritize_roll"
        selected = max(scores.items(), key=lambda item: item[1])[0]
        if all_low:
            selected = "pitch"
        self.axis_decision_rows.append(
            {
                "time_s": round(float(obs.time_s), 6),
                "residual_vector": {key: round(float(value), 8) for key, value in scores.items()},
                "selected_axis": selected,
                "selected_scale": None,
                "reason": reason,
                "pin_margins": {key: round(float(value), 8) for key, value in summary.items() if key.startswith("missing_") or key.endswith("_margin")},
                "key_margin": round(float(summary["key_margin"]), 8),
                "previous_correction_center": [float(v) for v in getattr(self, "_retained_center", np.zeros(6, dtype=float))],
            }
        )
        return selected, reason, summary

    def _start_terminal_interlock_recovery(self, obs: V38Observation, seat: np.ndarray) -> None:
        cfg = self._terminal_recovery_config()
        self._terminal_interlock_recovery_count += 1
        seat_target = seat + self._policy_offset()
        unload = seat_target.copy()
        unload[0] -= float(cfg.get("unload_x_m", 0.001))
        timeout_sample = self._safe_sample(obs)
        self._terminal_interlock = {
            "cycle": self._terminal_interlock_recovery_count,
            "start_time_s": round(float(obs.time_s), 6),
            "timeout_sample": timeout_sample,
            "timeout_summary": self._terminal_pin_summary(timeout_sample),
            "retained_center_before": [float(v) for v in self._retained_center],
            "seat_target": [float(v) for v in seat_target],
            "unload_target": [float(v) for v in unload],
            "baseline_unload_target": [float(v) for v in unload],
            "candidates": {},
            "x_dither_m": float(cfg.get("x_dither_m", 0.0005)),
            "unload_x_m": float(cfg.get("unload_x_m", 0.001)),
        }
        self._terminal_interlock_samples = []
        self._set_state("TERMINAL_INTERLOCK_RECOVERY_UNLOAD", obs)

    def _prepare_terminal_interlock_triplet(self, obs: V38Observation) -> None:
        rec = self._terminal_interlock
        axis, reason, summary = self._terminal_axis_from_residuals(obs)
        scales = self.config["probe_search"]["translation_scales_m"] if axis in {"Y", "Z"} else self.config["probe_search"]["rotation_scales_deg"]
        scale = float(scales[0])
        if self.axis_decision_rows:
            self.axis_decision_rows[-1]["selected_scale"] = scale
        delta = stage_delta(axis, scale)
        baseline = np.array(rec["baseline_unload_target"], dtype=float)
        rec.update(
            {
                "axis": axis,
                "axis_reason": reason,
                "axis_summary": summary,
                "scale": scale,
                "delta": [float(v) for v in delta],
                "candidate_order": ["baseline", "negative", "positive"],
                "phase": "move_unload",
                "selected_direction": "baseline",
                "baseline_unload_target": [float(v) for v in baseline],
                "negative_unload_target": [float(v) for v in baseline - delta],
                "positive_unload_target": [float(v) for v in baseline + delta],
            }
        )

    def _terminal_candidate_targets(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        rec = self._terminal_interlock
        unload = np.array(rec[f"{name}_unload_target"], dtype=float)
        load = unload.copy()
        load[0] += float(rec["x_dither_m"])
        return unload, load

    def _terminal_candidate_step(self, obs: V38Observation, name: str, next_state: str) -> tuple[np.ndarray, str]:
        rec = self._terminal_interlock
        cfg = self._terminal_recovery_config()
        hold_s = float(cfg.get("hold_s", 0.12))
        min_samples = int(cfg.get("minimum_samples", 5))
        timeout_s = float(cfg.get("move_timeout_s", 1.2))
        unload, load = self._terminal_candidate_targets(name)
        candidate = rec.setdefault("candidates", {}).setdefault(name, {"samples": []})
        phase = candidate.get("phase", "move_unload")
        if phase == "move_unload":
            if self._stage_converged(obs, unload, tol=0.0012) or obs.time_s - self._state_enter_time >= timeout_s:
                candidate["unload_qpos_before"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "move_load"
                candidate["phase_time_s"] = float(obs.time_s)
            return unload, f"terminal_{name}_move_unload"
        if phase == "move_load":
            if self._stage_converged(obs, load, tol=0.0012) or float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= timeout_s:
                candidate["load_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "hold_load"
                candidate["phase_time_s"] = float(obs.time_s)
                self._terminal_interlock_samples = []
            return load, f"terminal_{name}_move_load"
        if phase == "hold_load":
            self._terminal_interlock_samples.append(self._safe_sample(obs))
            if float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= hold_s and len(self._terminal_interlock_samples) >= min_samples:
                candidate["samples"] = list(self._terminal_interlock_samples)
                candidate["aggregate"] = robust_aggregate(self._terminal_interlock_samples)
                candidate["hold_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "return_unload"
                candidate["phase_time_s"] = float(obs.time_s)
            return load, f"terminal_{name}_hold_load"
        if self._stage_converged(obs, unload, tol=0.0012) or float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= timeout_s:
            candidate["unload_qpos_after"] = [float(v) for v in obs.stage_qpos[:6]]
            candidate["force_unloaded"] = self._safe_sample(obs)["delta_force_n"] <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
            candidate["achieved_x_dither_m"] = float(candidate.get("load_qpos", [0.0])[0]) - float(candidate.get("unload_qpos_before", [0.0])[0])
            self._set_state(next_state, obs)
        return unload, f"terminal_{name}_return_unload"

    def _terminal_aggregate_score(self, aggregate: dict[str, Any]) -> float:
        cfg = self._terminal_recovery_config()
        pins = aggregate.get("seat_pin_compression_median", {})
        ul = float(pins.get("upper_left", 0.0))
        ur = float(pins.get("upper_right", 0.0))
        ll = float(pins.get("lower_left", 0.0))
        lr = float(pins.get("lower_right", 0.0))
        min_seat = min(ul, ur, ll, lr)
        spread = max(ul, ur, ll, lr) - min_seat
        lr_diff = abs(0.5 * (ul + ll) - 0.5 * (ur + lr))
        ul_diff = abs(0.5 * (ul + ur) - 0.5 * (ll + lr))
        diagonal = abs((ul + lr) - (ur + ll))
        key_signal = float(aggregate.get("key_interlock_margin", {}).get("median", 0.0))
        force = float(aggregate.get("force_peak_n", {}).get("max", 0.0))
        grip = float(aggregate.get("grip_valid_fraction", 0.0))
        return (
            3.0 * min_seat
            + 2.0 * key_signal
            - 1.0 * spread
            - 0.75 * lr_diff
            - 0.75 * ul_diff
            - 0.5 * diagonal
            - 0.05 * max(0.0, force - float(cfg.get("force_penalty_n", 18.0)))
            + 0.2 * grip
        )

    def _terminal_interlock_apply_target(self, obs: V38Observation) -> np.ndarray:
        rec = self._terminal_interlock
        if "decision" not in rec:
            self._finish_terminal_interlock_triplet(obs)
        selected = rec.get("selected_direction", "baseline")
        target = np.array(rec.get(f"{selected}_unload_target", rec["baseline_unload_target"]), dtype=float)
        if selected == "baseline" or self._stage_converged(obs, target, tol=0.0012):
            if selected != "baseline" and not rec.get("center_committed"):
                self._retained_center = np.array(rec["proposed_center"], dtype=float)
                self._last_correction_tick = self._control_tick
                rec["center_committed"] = True
            self._set_state("TERMINAL_INTERLOCK_REINSERT", obs)
        return target

    def _finish_terminal_interlock_triplet(self, obs: V38Observation) -> None:
        rec = self._terminal_interlock
        cfg = self._terminal_recovery_config()
        scores: dict[str, float] = {}
        valid: dict[str, bool] = {}
        x_amplitudes: dict[str, float] = {}
        for name in ("baseline", "negative", "positive"):
            cand = rec["candidates"].get(name, {})
            aggregate = cand.get("aggregate", {})
            scores[name] = self._terminal_aggregate_score(aggregate)
            x_amplitudes[name] = float(cand.get("achieved_x_dither_m", 0.0))
            valid[name] = bool(
                int(aggregate.get("sample_count", 0)) >= int(cfg.get("minimum_samples", 5))
                and float(aggregate.get("grip_valid_fraction", 0.0)) > 0.8
                and float(aggregate.get("force_peak_n", {}).get("max", 999.0)) <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
                and cand.get("force_unloaded", False)
            )
        baseline_score = scores.get("baseline", -99.0)
        margin = float(cfg.get("score_margin", 0.01))
        x_tol = 0.00008
        achieved_values = list(x_amplitudes.values())
        equal_x = bool(achieved_values and max(achieved_values) - min(achieved_values) <= x_tol)
        selected = "baseline"
        if equal_x:
            choices = [name for name in ("negative", "positive") if valid.get(name) and scores[name] >= baseline_score + margin]
            if choices:
                selected = max(choices, key=lambda name: scores[name])
        old_center = np.array(self._retained_center, dtype=float)
        proposed = old_center.copy()
        if selected != "baseline":
            sign = -1.0 if selected == "negative" else 1.0
            beta = float(cfg.get("apply_beta", 0.85))
            proposed = self._clamp_center(old_center + beta * sign * stage_delta(str(rec["axis"]), float(rec["scale"])))
        row = {
            "simulation_time_s": round(float(obs.time_s), 6),
            "cycle": int(rec["cycle"]),
            "axis": rec.get("axis"),
            "scale": rec.get("scale"),
            "reason": rec.get("axis_reason"),
            "timeout_summary": rec.get("timeout_summary"),
            "retained_center_before": rec.get("retained_center_before"),
            "baseline_target": rec.get("baseline_unload_target"),
            "negative_target": rec.get("negative_unload_target"),
            "positive_target": rec.get("positive_unload_target"),
            "x_dither_m": rec.get("x_dither_m"),
            "achieved_x_dither_m": x_amplitudes,
            "commanded_equal_x_dither": True,
            "achieved_x_dither_spread_m": max(achieved_values) - min(achieved_values) if achieved_values else 0.0,
            "equal_x_dither": bool(equal_x),
            "unload_between_candidates": True,
            "scores": {key: round(float(value), 8) for key, value in scores.items()},
            "candidate_eligible": valid,
            "selected_direction": selected,
            "commit": selected != "baseline",
            "rollback": selected == "baseline",
            "proposed_center": [float(v) for v in proposed],
            "retained_center_after": [float(v) for v in (proposed if selected != "baseline" else old_center)],
            "rejected_reason": None if selected != "baseline" else "no terminal candidate improved combined interlock score",
            "candidate_aggregates": {name: rec["candidates"].get(name, {}).get("aggregate", {}) for name in ("baseline", "negative", "positive")},
        }
        rec["decision"] = row
        rec["selected_direction"] = selected
        rec["proposed_center"] = [float(v) for v in proposed]
        self.interlock_recovery_rows.append(row)
        self.candidate_acceptance_rows.append(row)

    def _seat_evidence_ok(self, obs: V38Observation) -> bool:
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
            "contact_signature_stable": bool(sample["interlock_valid"]),
            "contact_cloud_pins_valid": bool(sample["interlock_valid"]),
            "combined_interlock_decision_valid": bool(sample["combined_interlock"]["valid"]),
            "pin_velocity_low": max(abs(float(v)) for v in obs.seat_pin_vel.values()) <= float(self.config.get("contact_cloud_pins", {}).get("max_velocity_mps", 0.010)),
            "correction_center_stable": bool(self._pending_candidate is None),
            "accepted_center_or_centered_exit": bool(recent_correction or sample["interlock_valid"]),
            "not_jam": self.state != "JAM_BACKOFF",
        }
        interlock_predicates = sample["combined_interlock"].get("predicates", {})
        interlock_residuals = sample["combined_interlock"].get("residuals", {})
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
                "four_seat_valid": bool(sample["four_seat_valid"]),
                "key_valid": bool(sample["key_valid"]),
                "depth_valid": bool(sample["depth_valid"]),
                "combined_interlock_valid": bool(sample["combined_interlock"]["valid"]),
                "combined_interlock_predicates": {k: bool(v) for k, v in interlock_predicates.items()},
                "combined_interlock_residuals": {k: round(float(v), 8) for k, v in interlock_residuals.items()},
                "progress_derivative_m": round(float(derivative), 8),
                "progress_window_m": round(float(movement), 8),
                **{k: bool(v) for k, v in predicates.items()},
            }
        )
        return bool(all(predicates.values()))

    def _jam_detected(self, obs: V38Observation) -> bool:
        if not self.config.get("jam_backoff", {}).get("enabled", True):
            return False
        if obs.time_s - self._state_enter_time < 0.20:
            return False
        sample = self._safe_sample(obs)
        target = self._target_stage("bridge_nominal_seat_stage") + self._policy_offset()
        advancing = float(target[0]) > float(obs.stage_qpos[0]) + 0.001
        load_rise = sample["delta_compliance_x_m"] > float(self.config.get("jam_backoff", {}).get("min_compliance_x_m", 0.0015)) or sample["delta_force_n"] > float(self.config.get("jam_backoff", {}).get("min_force_n", 25.0))
        return bool(advancing and load_rise)

    def _begin_probe(self, obs: V38Observation, contact: np.ndarray) -> None:
        self._retained_center = getattr(self, "_retained_center", np.zeros(6, dtype=float))
        self._probe_index = getattr(self, "_probe_index", 0)
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        if self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
            return
        dynamic_plan = probe_sequence(self.config, self._axis_priority(obs))
        if not dynamic_plan:
            self._set_state("AXIAL_INSERT", obs)
            return
        axis, scale = dynamic_plan[min(self._probe_index, len(dynamic_plan) - 1)]
        if self.axis_decision_rows:
            self.axis_decision_rows[-1]["selected_scale"] = float(scale)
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

    def _probe_step(self, obs: V38Observation) -> tuple[np.ndarray, str]:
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
        self._begin_probe(obs, self._target_stage("bridge_contact_stage"))
        return self._target_stage("bridge_contact_stage") + self._policy_offset(), "select_probe_candidate"

    def _hold_done(self, obs: V38Observation) -> bool:
        return bool(
            obs.time_s - self._state_enter_time >= float(self.config["probe_search"]["hold_time_s"])
            and len(self._window_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _probe_timed_out(self, obs: V38Observation) -> bool:
        return bool(obs.time_s - self._state_enter_time >= float(self.config["probe_search"].get("move_timeout_s", 1.5)))

    def _probe_persistent(self, key: str, condition: bool) -> bool:
        counts = self._probe.setdefault("reach_counts", {})
        counts[key] = int(counts.get(key, 0)) + 1 if condition else 0
        return counts[key] >= 2

    def _finish_unreached_probe(self, obs: V38Observation, reason: str) -> None:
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
        if self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._advance_after_probe_selection(obs)

    def _select_probe(self, obs: V38Observation) -> None:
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
        obs: V38Observation,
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

    def _candidate_verification_done(self, obs: V38Observation) -> bool:
        return bool(
            self._verification_start_time is not None
            and obs.time_s - self._verification_start_time >= float(self.config.get("candidate_acceptance", {}).get("verification_hold_s", self.config["probe_search"]["hold_time_s"]))
            and len(self._verification_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _finish_candidate_verification(self, obs: V38Observation) -> None:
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

    def _maybe_jam_or_advance_after_rejection(self, obs: V38Observation, row: dict[str, Any]) -> None:
        threshold = float(self.config["probe_search"]["minimum_improvement_margin"])
        epsilon = float(self.config.get("jam_backoff", {}).get("score_epsilon", threshold))
        if self.uses_probe_scores and self._consecutive_no_improve_probes >= 2 and float(row.get("improvement_margin", 0.0)) < epsilon and self._jam_retry_count < 2:
            self._start_probe_jam_backoff(obs)
            row["rejected_reason"] = "two_consecutive_probe_score_stalls_triggered_jam_backoff"
        else:
            self._advance_after_probe_selection(obs)

    def _advance_after_probe_selection(self, obs: V38Observation) -> None:
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        if self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._begin_probe(obs, self._target_stage("bridge_contact_stage"))

    def _start_axial_diagnostic(self, obs: V38Observation, contact: np.ndarray) -> None:
        self._axial_diagnostic_reference = np.array(obs.stage_qpos[:6], dtype=float)
        if np.linalg.norm(self._axial_diagnostic_reference - contact) > 0.006:
            self._axial_diagnostic_reference = contact.copy()
        amplitude = float(self.config.get("axial_diagnostic", {}).get("x_dither_m", 0.0005))
        self._axial_diagnostic_target = self._axial_diagnostic_reference.copy()
        self._axial_diagnostic_target[0] += amplitude
        self._axial_diagnostic_samples = []
        self._axial_diagnostic_used = True
        self._set_state("AXIAL_DIAGNOSTIC_LOAD", obs)

    def _finish_axial_diagnostic(self, obs: V38Observation) -> bool:
        aggregate = robust_aggregate(self._axial_diagnostic_samples)
        cfg = self.config.get("axial_diagnostic", {})
        progress = float(aggregate.get("estimated_progress_m", {}).get("max", 0.0)) - float(aggregate.get("estimated_progress_m", {}).get("median", 0.0))
        force = float(aggregate.get("force_peak_n", {}).get("max", 0.0))
        contact = float(aggregate.get("nose_total_n", {}).get("median", 0.0))
        grip = float(aggregate.get("grip_valid_fraction", 0.0))
        min_progress = 0.45 * float(cfg.get("x_dither_m", 0.0005))
        passed = bool(
            grip > 0.8
            and force <= float(cfg.get("max_force_n", 12.0))
            and progress >= min_progress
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

    def _start_probe_jam_backoff(self, obs: V38Observation) -> None:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        self._jam_backoff_target = current.copy()
        self._jam_backoff_target[0] -= 0.0015
        self._jam_retry_count += 1
        policy_reset = self._policy.apply_jam_penalty(self.config) if self.uses_probe_scores else None
        if policy_reset is not None:
            self.policy_updates.append({"jam_policy_reset": policy_reset, "time_s": round(float(obs.time_s), 6)})
        self._jam_resume_probe_index = self._probe_index + 1
        self._set_state("JAM_BACKOFF", obs)

    def _start_axial_jam_backoff(self, obs: V38Observation) -> None:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        self._jam_backoff_target = current.copy()
        self._jam_backoff_target[0] -= 0.0015
        self._jam_retry_count += 1
        policy_reset = self._policy.apply_jam_penalty(self.config) if self.uses_probe_scores else None
        if policy_reset is not None:
            self.policy_updates.append({"jam_policy_reset": policy_reset, "time_s": round(float(obs.time_s), 6)})
        self._jam_resume_probe_index = getattr(self, "_probe_index", 0)
        self._set_state("JAM_BACKOFF", obs)


class V38OpenLoopInsertionBaseline(V38BaseController):
    controller_name = v38_names.OPEN_LOOP


class V38SensorBlindProbeAblation(V38BaseController):
    controller_name = v38_names.SENSOR_BLIND_ABLATION
    executes_probe_motion = True
    uses_probe_scores = False
    max_probe_triplets = 1


class V38PhysicalProbeController(V38BaseController):
    controller_name = v38_names.TACTILE_PROBE
    executes_probe_motion = True
    uses_probe_scores = True
