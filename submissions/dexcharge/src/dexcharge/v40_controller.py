from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from . import v40_names
from .bridge_grip_supervisor import BridgeGripSupervisor
from .grasp_controller import RateLimiter
from .v40_observation import V40Observation
from .v40_probe import candidate_eligible, probe_sequence, robust_aggregate, score_candidate, stage_delta, strict_probe_reach_report
from .v23_policy import PolicyState
from .v40_interlock import combined_interlock_decision
from .v49_survey import combine_pose_estimates, fit_axis_from_two_depth_centers, fit_parabolic_center


@dataclass(frozen=True)
class V40Command:
    ctrl: np.ndarray
    state: str
    reason: str


class V40BaseController:
    controller_name = "V40BaseController"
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
        self._terminal_x_reseat_count = 0
        self._terminal_interlock: dict[str, Any] | None = None
        self._terminal_interlock_samples: list[dict[str, Any]] = []
        self.interlock_recovery_rows: list[dict[str, Any]] = []
        self.x_reseat_rows: list[dict[str, Any]] = []
        self.progressive_x_advance_rows: list[dict[str, Any]] = []
        self.x_rollback_events: list[dict[str, Any]] = []
        self.terminal_regrip_events: list[dict[str, Any]] = []
        self.terminal_candidate_score_rows: list[dict[str, Any]] = []
        self.leadin_recovery_rows: list[dict[str, Any]] = []
        self.leadin_candidate_score_rows: list[dict[str, Any]] = []
        self.leadin_axis_decision_rows: list[dict[str, Any]] = []
        self.terminal_grip_stabilization_rows: list[dict[str, Any]] = []
        self.final_seat_advance_rows: list[dict[str, Any]] = []
        self.near_seat_capture_rows: list[dict[str, Any]] = []
        self.near_seat_candidate_acceptance_rows: list[dict[str, Any]] = []
        self.pin_residual_rows: list[dict[str, Any]] = []
        self.boundary_y_sweep_rows: list[dict[str, Any]] = []
        self.boundary_z_sweep_rows: list[dict[str, Any]] = []
        self.boundary_center_commit_rows: list[dict[str, Any]] = []
        self.boundary_yaw_estimate_rows: list[dict[str, Any]] = []
        self.boundary_grip_event_rows: list[dict[str, Any]] = []
        self.survey_peck_rows: list[dict[str, Any]] = []
        self.survey_y_profile_rows: list[dict[str, Any]] = []
        self.survey_z_profile_rows: list[dict[str, Any]] = []
        self.survey_two_depth_rows: list[dict[str, Any]] = []
        self.survey_pose_rows: list[dict[str, Any]] = []
        self.aligned_insertion_rows: list[dict[str, Any]] = []
        self.throat_sweep_rows: list[dict[str, Any]] = []
        self.throat_center_commit_rows: list[dict[str, Any]] = []
        self.throat_yaw_estimate_rows: list[dict[str, Any]] = []
        self._retained_center = np.zeros(6, dtype=float)
        self._near_seat_interlock_invalid_s = 0.0
        self._terminal_regrip_before: dict[str, Any] | None = None
        self._terminal_regrip_target: np.ndarray | None = None
        self._leadin_recovery_count = 0
        self._leadin_recovery: dict[str, Any] | None = None
        self._leadin_recovery_samples: list[dict[str, Any]] = []
        self._leadin_progress_history: list[tuple[float, float]] = []
        self._leadin_axis_attempts: dict[str, int] = {}
        self._terminal_grip_stabilization_before: dict[str, Any] | None = None
        self._terminal_grip_stabilization_target: np.ndarray | None = None
        self._terminal_grip_stabilized_this_episode = False
        self._final_seat_advance_count = 0
        self._final_seat_advance: dict[str, Any] | None = None
        self._final_seat_samples: list[dict[str, Any]] = []
        self._near_seat_capture_count = 0
        self._near_seat_capture: dict[str, Any] | None = None
        self._near_seat_capture_samples: list[dict[str, Any]] = []
        self._near_seat_axis_attempts: dict[str, int] = {}
        self._near_seat_capture_committed = False
        self._near_seat_final_x_regressed = False
        self._boundary_sweep_count = 0
        self._boundary_sweep: dict[str, Any] | None = None
        self._survey_count = 0
        self._survey: dict[str, Any] | None = None
        self._survey_attempted = False
        self._survey_completed = False
        self._throat_sweep_count = 0
        self._throat_sweep: dict[str, Any] | None = None
        self._throat_sweep_attempted = False
        self._throat_sweep_completed = False
        self._throat_resume_target: np.ndarray | None = None
        self._policy = PolicyState()
        self.policy_updates: list[dict[str, Any]] = []

    def initial_ctrl(self) -> np.ndarray:
        return self._last_ctrl.copy()

    def _set_state(self, state: str, obs: V40Observation, reason: str = "") -> None:
        if state != self.state:
            self.state = state
            self._state_enter_time = obs.time_s
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.bridge_config["controller"][key], dtype=float)

    def _stage_converged(self, obs: V40Observation, target: np.ndarray, tol: float = 0.003) -> bool:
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

    def _probe_motion_reached(self, obs: V40Observation, target: np.ndarray, baseline: np.ndarray, direction: float, axis: str, scale: float) -> bool:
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

    def _probe_baseline_reached(self, obs: V40Observation, target: np.ndarray, baseline: np.ndarray, axis: str, scale: float) -> bool:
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

    def _active_fingers(self, obs: V40Observation) -> int:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return sum(1 for digit, value in obs.fingertip_touch.items() if float(value) >= float(thresholds[digit]))

    def _grip_ok(self, obs: V40Observation) -> bool:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return self._active_fingers(obs) >= 4 and float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])

    def _terminal_regrip_ok(self, obs: V40Observation) -> bool:
        if self._grip_ok(obs):
            return True
        cfg = self._terminal_recovery_config()
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        non_thumb = sum(
            1
            for digit, value in obs.fingertip_touch.items()
            if digit != "thumb" and float(value) >= float(thresholds[digit])
        )
        thumb_ok = float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])
        return bool(
            non_thumb >= int(cfg.get("terminal_regrip_min_non_thumb_fingers", 3))
            and (thumb_ok or not bool(cfg.get("terminal_regrip_require_thumb", True)))
        )

    def _apply_grip(self, ctrl: np.ndarray, obs: V40Observation) -> None:
        if self.state in v40_names.TERMINAL_STATES:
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

    def _capture_contact_baseline(self, obs: V40Observation) -> None:
        self._contact_baseline = {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": dict(obs.nose_touch),
            "seat": dict(obs.seat_touch),
        }

    def _latch_contact_reference(self, obs: V40Observation) -> None:
        if self._contact_stage_qpos is None:
            self._contact_stage_qpos = np.array(obs.stage_qpos[:6], dtype=float)
            self._contact_compliance_qpos = np.array(obs.compliance_qpos[:6], dtype=float)

    def _estimated_progress_m(self, obs: V40Observation) -> float:
        if self._contact_stage_qpos is None or self._contact_compliance_qpos is None:
            return 0.0
        offset = float(self.config.get("progress_estimator", {}).get("contact_depth_offset_m", 0.0))
        stage_delta_x = float(obs.stage_qpos[0]) - float(self._contact_stage_qpos[0])
        compliance_delta_x = float(obs.compliance_qpos[0]) - float(self._contact_compliance_qpos[0])
        return max(0.0, offset + stage_delta_x + compliance_delta_x)

    def _safe_sample(self, obs: V40Observation) -> dict[str, Any]:
        baseline = self._contact_baseline or {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": {},
        }
        force_delta = float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - baseline["wrist_force"]))
        torque_delta = float(np.linalg.norm(np.array(obs.wrist_torque, dtype=float) - baseline["wrist_torque"]))
        compliance_delta = np.array(obs.compliance_qpos[:6], dtype=float) - baseline["compliance"]
        nose = {key: float(obs.nose_touch.get(key, 0.0)) for key in v40_names.NOSE_CHANNELS}
        seat = {key: float(obs.seat_touch.get(key, 0.0)) for key in v40_names.SEAT_CHANNELS}
        pin_comp = {key: float(obs.seat_pin_compression.get(key, 0.0)) for key in v40_names.PIN_CHANNELS}
        pin_touch = {key: float(obs.seat_pin_touch.get(key, 0.0)) for key in v40_names.PIN_CHANNELS}
        pin_pos = {key: float(obs.seat_pin_pos.get(key, 0.0)) for key in v40_names.PIN_CHANNELS}
        pin_vel = {key: float(obs.seat_pin_vel.get(key, 0.0)) for key in v40_names.PIN_CHANNELS}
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
        seat_change = sum(abs(seat[key] - float(seat_baseline.get(key, 0.0))) for key in v40_names.SEAT_CHANNELS)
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
            "terminal_regrip_valid": self._terminal_regrip_ok(obs),
            "fingertip_touch": {key: float(value) for key, value in obs.fingertip_touch.items()},
            "stage_qpos": [float(v) for v in obs.stage_qpos[:6]],
            "stage_qvel": [float(v) for v in obs.stage_qvel[:6]],
        }

    def _centered_contact_ok(self, obs: V40Observation) -> bool:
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

    def _contact_evidence_count(self, obs: V40Observation) -> int:
        sample = self._safe_sample(obs)
        cfg = self.config["contact"]
        return (
            int(sample["nose_total_n"] > float(cfg["nose_noise_n"]))
            + int(sample["delta_force_n"] > float(cfg["delta_force_n"]))
            + int(sample["delta_torque_nm"] > float(cfg["delta_torque_nm"]))
            + int(sample["delta_compliance_x_m"] > float(cfg["delta_compliance_x_m"]))
            + int(sample["delta_compliance_yz_m"] > float(cfg["delta_compliance_yz_m"]))
        )

    def _physical_contact_confirmed(self, obs: V40Observation) -> bool:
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

    def _axis_priority(self, obs: V40Observation) -> tuple[str, ...]:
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

    def step(self, obs: V40Observation) -> V40Command:
        self._control_tick += 1
        ctrl = self._last_ctrl.copy()
        target = np.array(ctrl[:6], dtype=float)
        preinsert = self._target_stage("bridge_preinsert_stage")
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        reason = "hold"
        if self.uses_probe_scores and self.state not in {"GRASP_HANDOFF", "HANDOFF_VERIFY", "PREINSERT_TRANSIT", "PREINSERT_VERIFY"} and self.state not in v40_names.TERMINAL_STATES:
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
            if self.controller_name == v40_names.TACTILE_PROBE and self._survey_enabled() and not self._survey_attempted:
                self._start_survey(obs, contact, seat, "contact_confirm_active_tactile_survey")
                target = np.array(self._survey["start_target"], dtype=float)
                reason = "start_active_tactile_survey"
            elif self.controller_name == v40_names.TACTILE_PROBE and not self._centered_contact_ok(obs) and self._mouth_boundary_sweep_needed(obs):
                self._start_boundary_sweep(obs, seat, "contact_confirm_mouth_boundary_sweep")
                target = np.array(self._boundary_sweep["hold_target"], dtype=float)
                reason = "start_mouth_boundary_sweep_before_insert"
            elif self.executes_probe_motion:
                if self._centered_contact_ok(obs):
                    self._start_axial_diagnostic(obs, contact)
                    reason = "begin_physical_axial_diagnostic"
                else:
                    self._begin_probe(obs, contact)
                    reason = "begin_physical_probe"
            else:
                self._set_state("AXIAL_INSERT", obs)
                reason = "open_loop_no_probe"
        elif self.state == "SURVEY_PREP":
            target = np.array(self._survey["start_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= float(self._survey_config().get("grip_settle_s", 0.20))) or obs.time_s - self._state_enter_time >= 0.65:
                self._prepare_survey_line(obs, "Y", depth_name="mouth")
                target = np.array(self._survey["peck"]["start_target"], dtype=float)
                self._set_state("SURVEY_Y_LINE", obs)
                reason = "survey_y_line_start"
        elif self.state == "SURVEY_Y_LINE":
            target, reason = self._survey_peck_line_step(obs, "Y", "SURVEY_Z_LINE")
        elif self.state == "SURVEY_Z_LINE":
            target, reason = self._survey_peck_line_step(obs, "Z", "SURVEY_FIT_MOUTH_CENTER")
        elif self.state == "SURVEY_FIT_MOUTH_CENTER":
            target = np.array(self._survey["start_target"], dtype=float)
            self._finish_mouth_survey(obs)
            if self._survey.get("mouth_valid"):
                self._set_state("SURVEY_THROAT_REFINE_PREP", obs)
                reason = "survey_mouth_center_valid"
            else:
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "survey_mouth_center_invalid_neutral_exit"
        elif self.state == "SURVEY_THROAT_REFINE_PREP":
            target = np.array(self._survey["throat_start_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.12) or obs.time_s - self._state_enter_time >= 0.75:
                self._prepare_survey_line(obs, "Y", depth_name="throat")
                target = np.array(self._survey["peck"]["start_target"], dtype=float)
                self._set_state("SURVEY_THROAT_CENTER_MEASURE", obs)
                reason = "survey_throat_center_measure_start"
        elif self.state == "SURVEY_THROAT_CENTER_MEASURE":
            target, reason = self._survey_throat_step(obs)
        elif self.state == "SURVEY_FIT_AXIS":
            target = np.array(self._survey.get("start_target", obs.stage_qpos[:6]), dtype=float)
            self._finish_survey_axis_fit(obs)
            self._set_state("SURVEY_APPLY_POSE", obs)
            reason = "survey_axis_fit_complete"
        elif self.state == "SURVEY_APPLY_POSE":
            target = self._apply_survey_pose(obs)
            self._set_state("SURVEY_ALIGNED_INSERT", obs)
            reason = "survey_pose_applied"
        elif self.state == "SURVEY_ALIGNED_INSERT":
            target = self._survey_aligned_insert_target(obs, seat)
            reason = "survey_aligned_insert"
            if self._stage_converged(obs, target, tol=0.0020) or obs.time_s - self._state_enter_time >= float(self._survey_config().get("aligned_insert_timeout_s", 2.2)):
                self._set_state("PHYSICAL_INTERLOCK_VERIFY", obs)
                self._seat_persistence_s = 0.0
                reason = "survey_aligned_insert_begin_interlock_verify"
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
            if self._probe_leadin_recovery_ready(obs) or self._shallow_leadin_jam_detected(obs):
                self._start_leadin_recovery(obs, seat, "probe_loop_shallow_leadin_jam_escape")
                target = np.array(self._leadin_recovery["unload_target"], dtype=float)
                reason = "old_probe_loop_start_leadin_recovery"
            elif self._probe_terminal_recovery_ready(obs, seat):
                self._start_terminal_interlock_recovery(obs, seat)
                target = np.array(self._terminal_interlock["unload_target"], dtype=float)
                reason = "old_probe_loop_start_terminal_interlock_recovery"
            else:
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
            if self._near_depth_grip_stabilization_ready(obs):
                self._start_terminal_grip_stabilization(obs, "near_depth_before_terminal_recovery")
                target = np.array(obs.stage_qpos[:6], dtype=float)
                reason = "near_depth_interlock_invalid_start_grip_stabilization"
            elif not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_insert"
            elif self._throat_sweep_needed(obs):
                self._start_throat_sweep(obs, seat, "axial_insert_throat_bilateral_sweep")
                target = np.array(self._throat_sweep["hold_target"], dtype=float)
                reason = "start_throat_bilateral_sweep"
            elif self._shallow_leadin_jam_detected(obs) and not self._mouth_boundary_sweep_succeeded():
                self._start_leadin_recovery(obs, seat, "axial_insert_shallow_leadin_jam")
                target = np.array(self._leadin_recovery["unload_target"], dtype=float)
                reason = "shallow_leadin_jam_start_recovery"
            elif self._near_seat_pose_capture_needed(obs) and not self._mouth_boundary_sweep_succeeded():
                self._start_near_seat_pose_capture(obs, "axial_insert_near_seat_pin_residual")
                target = np.array(self._near_seat_capture["preload_target"], dtype=float)
                reason = "near_seat_pin_residual_start_capture"
            elif self._lead_in_recovered_near_seat(obs) and not self._mouth_boundary_sweep_succeeded():
                self._start_final_seat_advance(obs, seat, "axial_insert_leadin_recovered_near_seat")
                target = np.array(self._final_seat_advance["hold_target"], dtype=float)
                reason = "lead_in_recovered_near_seat_start_final_seat_advance"
            elif self._jam_detected(obs):
                self._start_axial_jam_backoff(obs)
                reason = "progress_stall_load_rise"
            elif self._early_interlock_recovery_ready(obs, target):
                self._start_terminal_interlock_recovery(obs, seat)
                reason = "near_seat_interlock_invalid_start_terminal_recovery"
            elif self._stage_converged(obs, target):
                if self.controller_name == v40_names.TACTILE_PROBE:
                    self._set_state("PHYSICAL_INTERLOCK_VERIFY", obs)
                    self._seat_persistence_s = 0.0
                    reason = "seat_target_reached_begin_physical_interlock_verify"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "neutral_attempt_finished_no_tactile_seat_claim"
        elif self.state == "PHYSICAL_INTERLOCK_VERIFY":
            target = seat + self._policy_offset()
            seat_ok = self._seat_evidence_ok(obs)
            if seat_ok:
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config.get("contact_cloud_pins", {}).get("persistence_s", self.config["seat_monitor"]["continuous_s"])):
                self._set_state("SEAT_CONFIRMED", obs)
                reason = "continuous_physical_pin_interlock"
            elif self._survey_completed:
                if obs.time_s - self._state_enter_time >= 0.85:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "survey_interlock_timeout_no_recovery"
                else:
                    reason = "survey_interlock_verify_wait_no_recovery"
            elif self._near_depth_grip_stabilization_ready(obs):
                self._start_terminal_grip_stabilization(obs, "physical_interlock_verify_before_recovery")
                target = np.array(obs.stage_qpos[:6], dtype=float)
                reason = "physical_interlock_invalid_start_grip_stabilization"
            elif self._near_seat_pose_capture_needed(obs):
                self._start_near_seat_pose_capture(obs, "physical_interlock_verify_pin_residual")
                target = np.array(self._near_seat_capture["preload_target"], dtype=float)
                reason = "physical_interlock_invalid_start_near_seat_capture"
            elif self._lead_in_recovered_near_seat(obs):
                self._start_final_seat_advance(obs, seat, "physical_interlock_verify_leadin_recovered_near_seat")
                target = np.array(self._final_seat_advance["hold_target"], dtype=float)
                reason = "physical_interlock_invalid_start_final_seat_advance"
            elif (
                not seat_ok
                and obs.time_s - self._state_enter_time >= float(self._terminal_recovery_config().get("early_invalid_s", 0.2))
                and self._terminal_recovery_available()
                and self._can_start_terminal_recovery_now(obs)
            ):
                self._start_terminal_interlock_recovery(obs, seat)
                reason = "early_physical_interlock_invalid_start_terminal_recovery"
            elif obs.time_s - self._state_enter_time >= 0.85:
                if self._terminal_recovery_available():
                    self._start_terminal_interlock_recovery(obs, seat)
                    reason = "physical_interlock_timeout_start_terminal_recovery"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "physical_interlock_timeout_recovery_budget_exhausted"
        elif self.state == "LEADIN_RECOVERY_UNLOAD":
            target = np.array(self._leadin_recovery["unload_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0015) and obs.time_s - self._state_enter_time >= 0.08) or obs.time_s - self._state_enter_time >= 0.45:
                self._set_state("LEADIN_RECOVERY_SWEEP_PREP", obs)
                reason = "leadin_recovery_unloaded"
        elif self.state == "LEADIN_RECOVERY_SWEEP_PREP":
            self._prepare_leadin_triplet(obs)
            target = np.array(self._leadin_recovery["baseline_unload_target"], dtype=float)
            self._set_state("LEADIN_RECOVERY_TEST_BASELINE", obs)
            reason = "leadin_recovery_axis_selected"
        elif self.state == "LEADIN_RECOVERY_TEST_BASELINE":
            target, reason = self._leadin_candidate_step(obs, "baseline", "LEADIN_RECOVERY_TEST_NEG")
        elif self.state == "LEADIN_RECOVERY_TEST_NEG":
            target, reason = self._leadin_candidate_step(obs, "negative", "LEADIN_RECOVERY_TEST_POS")
        elif self.state == "LEADIN_RECOVERY_TEST_POS":
            target, reason = self._leadin_candidate_step(obs, "positive", "LEADIN_RECOVERY_SELECT")
        elif self.state == "LEADIN_RECOVERY_SELECT":
            self._finish_leadin_triplet(obs)
            target = np.array(self._leadin_recovery["baseline_unload_target"], dtype=float)
            self._set_state("LEADIN_RECOVERY_APPLY", obs)
            reason = "leadin_recovery_candidate_selected"
        elif self.state == "LEADIN_RECOVERY_APPLY":
            target = self._leadin_apply_target(obs)
            reason = "leadin_recovery_apply_candidate"
        elif self.state == "LEADIN_RECOVERY_RETRY_INSERT":
            if self._near_seat_pose_capture_needed(obs):
                self._start_near_seat_pose_capture(obs, "leadin_recovery_retry_pin_residual")
                target = np.array(self._near_seat_capture["preload_target"], dtype=float)
                reason = "leadin_recovery_retry_start_near_seat_capture"
            elif self._lead_in_recovered_near_seat(obs):
                self._start_final_seat_advance(obs, seat, "leadin_recovery_retry_near_seat")
                target = np.array(self._final_seat_advance["hold_target"], dtype=float)
                reason = "leadin_recovery_retry_start_final_seat_advance"
            else:
                target = seat + self._policy_offset()
                self._set_state("AXIAL_INSERT", obs)
                reason = "leadin_recovery_retry_insert"
        elif self.state == "MOUTH_BOUNDARY_PREP":
            target = np.array(self._boundary_sweep["hold_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= float(self._boundary_sweep_config().get("grip_settle_s", 0.25))) or obs.time_s - self._state_enter_time >= 0.55:
                self._prepare_boundary_axis(obs, "Y")
                target = np.array(self._boundary_sweep["Y"]["pos_target"], dtype=float)
                self._set_state("MOUTH_BOUNDARY_Y_POS", obs)
                reason = "mouth_boundary_y_positive_sweep_start"
        elif self.state == "MOUTH_BOUNDARY_Y_POS":
            target, reason = self._boundary_axis_step(obs, "Y", "positive", "MOUTH_BOUNDARY_Y_RETURN")
        elif self.state == "MOUTH_BOUNDARY_Y_RETURN":
            target = np.array(self._boundary_sweep["Y"]["start_target"], dtype=float)
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= float(self._boundary_sweep_config().get("move_timeout_s", 0.75)):
                self._boundary_sweep["Y"]["return_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._refresh_boundary_direction_baseline(obs, "Y", "negative")
                self._set_state("MOUTH_BOUNDARY_Y_NEG", obs)
                reason = "mouth_boundary_y_returned_start_negative"
        elif self.state == "MOUTH_BOUNDARY_Y_NEG":
            target, reason = self._boundary_axis_step(obs, "Y", "negative", "MOUTH_BOUNDARY_Y_CENTER")
        elif self.state == "MOUTH_BOUNDARY_Y_CENTER":
            target = self._finish_boundary_axis(obs, "Y")
            reason = "mouth_boundary_y_center_commit_or_skip"
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= 0.55:
                self._prepare_boundary_axis(obs, "Z")
                target = np.array(self._boundary_sweep["Z"]["pos_target"], dtype=float)
                self._set_state("MOUTH_BOUNDARY_Z_POS", obs)
                reason = "mouth_boundary_z_positive_sweep_start"
        elif self.state == "MOUTH_BOUNDARY_Z_PREP":
            self._prepare_boundary_axis(obs, "Z")
            target = np.array(self._boundary_sweep["Z"]["pos_target"], dtype=float)
            self._set_state("MOUTH_BOUNDARY_Z_POS", obs)
            reason = "mouth_boundary_z_positive_sweep_start"
        elif self.state == "MOUTH_BOUNDARY_Z_POS":
            target, reason = self._boundary_axis_step(obs, "Z", "positive", "MOUTH_BOUNDARY_Z_RETURN")
        elif self.state == "MOUTH_BOUNDARY_Z_RETURN":
            target = np.array(self._boundary_sweep["Z"]["start_target"], dtype=float)
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= float(self._boundary_sweep_config().get("move_timeout_s", 0.75)):
                self._boundary_sweep["Z"]["return_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._refresh_boundary_direction_baseline(obs, "Z", "negative")
                self._set_state("MOUTH_BOUNDARY_Z_NEG", obs)
                reason = "mouth_boundary_z_returned_start_negative"
        elif self.state == "MOUTH_BOUNDARY_Z_NEG":
            target, reason = self._boundary_axis_step(obs, "Z", "negative", "MOUTH_BOUNDARY_Z_CENTER")
        elif self.state == "MOUTH_BOUNDARY_Z_CENTER":
            target = self._finish_boundary_axis(obs, "Z")
            reason = "mouth_boundary_z_center_commit_or_skip"
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= 0.55:
                self._finish_boundary_sweep(obs)
                target = seat + self._policy_offset()
                self._set_state("AXIAL_INSERT", obs)
                reason = "mouth_boundary_center_insert"
        elif self.state == "THROAT_SWEEP_PREP":
            target = np.array(self._throat_sweep["hold_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= float(self._throat_sweep_config().get("grip_settle_s", 0.16))) or obs.time_s - self._state_enter_time >= 0.75:
                self._prepare_throat_sweep_item(obs)
                target = np.array(self._throat_sweep["current"]["positive"]["target"], dtype=float)
                self._set_state("THROAT_SWEEP_POS", obs)
                reason = "throat_sweep_positive_start"
        elif self.state == "THROAT_SWEEP_POS":
            target, reason = self._throat_sweep_step(obs, "positive", "THROAT_SWEEP_RETURN")
        elif self.state == "THROAT_SWEEP_RETURN":
            target = np.array(self._throat_sweep["current"]["start_target"], dtype=float)
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= float(self._throat_sweep_config().get("move_timeout_s", 0.75)):
                self._refresh_throat_direction_baseline(obs, "negative")
                target = np.array(self._throat_sweep["current"]["negative"]["target"], dtype=float)
                self._set_state("THROAT_SWEEP_NEG", obs)
                reason = "throat_sweep_returned_start_negative"
        elif self.state == "THROAT_SWEEP_NEG":
            target, reason = self._throat_sweep_step(obs, "negative", "THROAT_SWEEP_CENTER")
        elif self.state == "THROAT_SWEEP_CENTER":
            target = self._finish_throat_sweep_item(obs)
            reason = "throat_sweep_item_finished"
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= 0.55:
                next_target = self._advance_or_finish_throat_sweep(obs, seat)
                target = np.array(next_target, dtype=float)
                reason = "throat_sweep_advance_or_finish"
        elif self.state == "THROAT_SWEEP_RESUME_UNLOAD":
            target = np.array(self._throat_resume_target if self._throat_resume_target is not None else obs.stage_qpos[:6], dtype=float)
            if self._stage_converged(obs, target, tol=0.0015) or obs.time_s - self._state_enter_time >= 0.65:
                self._throat_resume_target = None
                target = seat + self._policy_offset()
                self._set_state("AXIAL_INSERT", obs)
                reason = "throat_measurement_resumed_nominal_insert"
        elif self.state == "NEAR_SEAT_CAPTURE_PRELOAD":
            target = np.array(self._near_seat_capture["preload_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0010) and obs.time_s - self._state_enter_time >= float(self._near_seat_capture_config().get("grip_settle_s", 0.25))) or obs.time_s - self._state_enter_time >= 0.55:
                self._prepare_near_seat_capture_triplet(obs)
                target = np.array(self._near_seat_capture["baseline_target"], dtype=float)
                self._set_state("NEAR_SEAT_CAPTURE_TEST_BASELINE", obs)
                reason = "near_seat_capture_preload_ready"
        elif self.state == "NEAR_SEAT_CAPTURE_TEST_BASELINE":
            target, reason = self._near_seat_capture_candidate_step(obs, "baseline", "NEAR_SEAT_CAPTURE_TEST_NEG")
        elif self.state == "NEAR_SEAT_CAPTURE_TEST_NEG":
            target, reason = self._near_seat_capture_candidate_step(obs, "negative", "NEAR_SEAT_CAPTURE_TEST_POS")
        elif self.state == "NEAR_SEAT_CAPTURE_TEST_POS":
            target, reason = self._near_seat_capture_candidate_step(obs, "positive", "NEAR_SEAT_CAPTURE_SELECT")
        elif self.state == "NEAR_SEAT_CAPTURE_SELECT":
            self._finish_near_seat_capture_triplet(obs)
            target = np.array(self._near_seat_capture.get("baseline_target", obs.stage_qpos[:6]), dtype=float)
            self._set_state("NEAR_SEAT_CAPTURE_APPLY", obs)
            reason = "near_seat_capture_candidate_selected"
        elif self.state == "NEAR_SEAT_CAPTURE_APPLY":
            target = self._near_seat_capture_apply_target(obs)
            reason = "near_seat_capture_apply_candidate"
        elif self.state == "NEAR_SEAT_CAPTURE_VERIFY":
            target = np.array(self._near_seat_capture.get("verify_target", obs.stage_qpos[:6]), dtype=float)
            if self._seat_evidence_ok(obs):
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config.get("contact_cloud_pins", {}).get("persistence_s", self.config["seat_monitor"]["continuous_s"])):
                self._set_state("SEAT_CONFIRMED", obs)
                reason = "near_seat_capture_verified_physical_interlock"
            elif obs.time_s - self._state_enter_time >= float(self._near_seat_capture_config().get("verify_s", 0.18)):
                if self._near_seat_capture_can_start_final(obs):
                    self._start_final_seat_advance(obs, seat, "near_seat_capture_basin_improved")
                    target = np.array(self._final_seat_advance["hold_target"], dtype=float)
                    self._set_state("FINAL_SEAT_STABILIZE_GRIP", obs)
                    reason = "near_seat_capture_start_final_seat_advance"
                elif self._near_seat_capture_count < int(self._near_seat_capture_config().get("max_cycles", 6)) and self._near_seat_pose_capture_needed(obs):
                    self._start_near_seat_pose_capture(obs, "near_seat_capture_retry_residual")
                    target = np.array(self._near_seat_capture["preload_target"], dtype=float)
                    reason = "near_seat_capture_retry"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "near_seat_capture_no_basin_improvement_exit"
        elif self.state == "FINAL_SEAT_STABILIZE_GRIP":
            target = np.array(self._final_seat_advance.get("hold_target", obs.stage_qpos[:6]), dtype=float)
            if obs.time_s - self._state_enter_time >= float(self._final_seat_advance_config().get("grip_settle_s", 0.30)):
                self._prepare_final_seat_increment(obs)
                target = np.array(self._final_seat_advance["load_target"], dtype=float)
                self._set_state("FINAL_SEAT_ADVANCE_STEP", obs)
                reason = "final_seat_grip_stabilized_start_x_increment"
        elif self.state == "FINAL_SEAT_ADVANCE_STEP":
            target = np.array(self._final_seat_advance.get("load_target", obs.stage_qpos[:6]), dtype=float)
            if self._stage_converged(obs, target, tol=0.0010) or obs.time_s - self._state_enter_time >= float(self._final_seat_advance_config().get("move_timeout_s", 0.75)):
                self._final_seat_samples = []
                self._set_state("FINAL_SEAT_ADVANCE_HOLD", obs)
                reason = "final_seat_x_increment_reached_hold"
        elif self.state == "FINAL_SEAT_ADVANCE_HOLD":
            target = np.array(self._final_seat_advance.get("load_target", obs.stage_qpos[:6]), dtype=float)
            self._final_seat_samples.append(self._safe_sample(obs))
            cfg = self._final_seat_advance_config()
            if obs.time_s - self._state_enter_time >= float(cfg.get("hold_s", 0.12)) and len(self._final_seat_samples) >= int(cfg.get("minimum_samples", 5)):
                self._finish_final_seat_increment(obs)
                action = self._final_seat_advance.get("next_action")
                if action == "verify":
                    self._seat_persistence_s = 0.0
                    self._set_state("FINAL_SEAT_VERIFY_INTERLOCK", obs)
                    reason = "final_seat_increment_verify_interlock"
                elif action == "continue":
                    self._prepare_final_seat_increment(obs)
                    target = np.array(self._final_seat_advance["load_target"], dtype=float)
                    self._set_state("FINAL_SEAT_ADVANCE_STEP", obs)
                    reason = "final_seat_increment_continue"
                elif action == "rollback":
                    target = np.array(self._final_seat_advance.get("rollback_target", obs.stage_qpos[:6]), dtype=float)
                    self._set_state("FINAL_SEAT_ROLLBACK_OR_EXIT", obs)
                    reason = "final_seat_increment_rejected_rollback"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "final_seat_advance_exit_neutral"
        elif self.state == "FINAL_SEAT_VERIFY_INTERLOCK":
            target = np.array(self._final_seat_advance.get("verify_target", obs.stage_qpos[:6]), dtype=float)
            if self._seat_evidence_ok(obs):
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config.get("contact_cloud_pins", {}).get("persistence_s", self.config["seat_monitor"]["continuous_s"])):
                self._set_state("SEAT_CONFIRMED", obs)
                reason = "final_seat_advance_verified_physical_interlock"
            elif obs.time_s - self._state_enter_time >= float(self._final_seat_advance_config().get("verify_timeout_s", 0.35)):
                if self._final_seat_can_continue():
                    self._prepare_final_seat_increment(obs)
                    target = np.array(self._final_seat_advance["load_target"], dtype=float)
                    self._set_state("FINAL_SEAT_ADVANCE_STEP", obs)
                    reason = "final_seat_verify_timeout_continue_x_increment"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "final_seat_verify_timeout_exit_neutral"
        elif self.state == "FINAL_SEAT_ROLLBACK_OR_EXIT":
            target = np.array(self._final_seat_advance.get("rollback_target", obs.stage_qpos[:6]), dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.08) or obs.time_s - self._state_enter_time >= 0.45:
                self._finish_final_seat_rollback(obs)
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "final_seat_rollback_complete_exit_neutral"
        elif self.state == "TERMINAL_GRIP_STABILIZE":
            target = self._terminal_grip_stabilization_target.copy() if self._terminal_grip_stabilization_target is not None else np.array(obs.stage_qpos[:6], dtype=float)
            if obs.time_s - self._state_enter_time >= float(self._terminal_recovery_config().get("terminal_regrip_s", 0.4)):
                self._finish_terminal_grip_stabilization(obs)
                if self._near_seat_pose_capture_needed(obs):
                    self._start_near_seat_pose_capture(obs, "terminal_grip_stabilized_pin_residual")
                    target = np.array(self._near_seat_capture["preload_target"], dtype=float)
                    reason = "terminal_grip_stabilized_start_near_seat_capture"
                elif self._lead_in_recovered_near_seat(obs):
                    self._start_final_seat_advance(obs, seat, "terminal_grip_stabilized_partial_pin_near_seat")
                    target = np.array(self._final_seat_advance["hold_target"], dtype=float)
                    reason = "terminal_grip_stabilized_start_final_seat_advance"
                elif self._terminal_recovery_available():
                    self._start_terminal_interlock_recovery(obs, seat)
                    target = np.array(self._terminal_interlock["unload_target"], dtype=float)
                    reason = "terminal_grip_stabilized_start_interlock_recovery"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "terminal_grip_stabilized_recovery_budget_exhausted"
        elif self.state == "TERMINAL_INTERLOCK_RECOVERY_UNLOAD":
            target = np.array(self._terminal_interlock["unload_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.10) or obs.time_s - self._state_enter_time >= 0.35:
                self._terminal_interlock["initial_unload_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._terminal_interlock["initial_unload_reached"] = self._stage_converged(obs, target, tol=0.0012)
                self._set_state("TERMINAL_INTERLOCK_SELECT_AXIS", obs)
                reason = "terminal_recovery_unloaded"
        elif self.state == "TERMINAL_INTERLOCK_SELECT_AXIS":
            axis, axis_reason, summary = self._terminal_axis_from_residuals(obs)
            if axis == "X_RESEAT":
                max_x_reseats = int(self._terminal_recovery_config().get("max_x_reseat_cycles", 2))
                if self._terminal_x_reseat_count >= max_x_reseats:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    target = np.array(self._terminal_interlock["unload_target"], dtype=float)
                    reason = "all_pins_low_x_reseat_budget_exhausted"
                else:
                    self._prepare_terminal_x_reseat(obs, axis_reason, summary)
                    target = np.array(self._terminal_interlock["x_reseat_unload_target"], dtype=float)
                    self._set_state("TERMINAL_INTERLOCK_X_UNLOAD", obs)
                    reason = "all_pins_low_start_progressive_x_advance"
            else:
                self._prepare_terminal_interlock_triplet(obs, axis, axis_reason, summary)
                target = np.array(self._terminal_interlock["baseline_unload_target"], dtype=float)
                self._set_state("TERMINAL_INTERLOCK_PROBE_BASELINE", obs)
                reason = "terminal_recovery_axis_selected"
        elif self.state == "TERMINAL_INTERLOCK_X_UNLOAD":
            target = np.array(self._terminal_interlock["x_reseat_unload_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.08) or obs.time_s - self._state_enter_time >= 0.35:
                self._terminal_interlock["x_reseat_unload_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._terminal_interlock["progressive_step_start_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._set_state("TERMINAL_INTERLOCK_X_RESEAT_LOAD", obs)
                reason = "progressive_x_reference_ready"
        elif self.state == "TERMINAL_INTERLOCK_X_RESEAT_LOAD":
            target = np.array(self._terminal_interlock["x_reseat_load_target"], dtype=float)
            if self._stage_converged(obs, target, tol=0.0012) or obs.time_s - self._state_enter_time >= float(self._terminal_recovery_config().get("move_timeout_s", 1.2)):
                self._terminal_interlock["x_reseat_load_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                self._terminal_interlock_samples = []
                self._set_state("TERMINAL_INTERLOCK_X_RESEAT_HOLD", obs)
                reason = "progressive_x_advance_load_reached"
        elif self.state == "TERMINAL_INTERLOCK_X_RESEAT_HOLD":
            target = np.array(self._terminal_interlock["x_reseat_load_target"], dtype=float)
            self._terminal_interlock_samples.append(self._safe_sample(obs))
            hold_s = float(self._terminal_recovery_config().get("hold_s", 0.12))
            min_samples = int(self._terminal_recovery_config().get("minimum_samples", 5))
            if obs.time_s - self._state_enter_time >= hold_s and len(self._terminal_interlock_samples) >= min_samples:
                self._terminal_interlock["x_reseat_samples"] = list(self._terminal_interlock_samples)
                self._finish_terminal_x_reseat(obs)
                self._set_state("TERMINAL_INTERLOCK_X_RESEAT_UNLOAD_OR_VERIFY", obs)
                reason = "progressive_x_advance_sampled"
        elif self.state == "TERMINAL_INTERLOCK_X_RESEAT_UNLOAD_OR_VERIFY":
            row = self._terminal_interlock.get("x_reseat_row", {})
            action = self._terminal_interlock.get("x_reseat_next_action")
            if row.get("pending_regrip"):
                target = np.array(self._terminal_interlock.get("regrip_target", obs.stage_qpos[:6]), dtype=float)
                self._terminal_regrip_before = self._safe_sample(obs)
                self._terminal_regrip_target = target.copy()
                self._set_state("TERMINAL_REGRIP_SETTLE", obs)
                reason = "progressive_x_improved_but_grip_weak_start_regrip"
            elif action == "continue":
                self._prepare_next_progressive_x_increment(obs)
                target = np.array(self._terminal_interlock["x_reseat_load_target"], dtype=float)
                self._set_state("TERMINAL_INTERLOCK_X_RESEAT_LOAD", obs)
                reason = "progressive_x_continue_next_increment"
            elif action == "rollback":
                target = np.array(self._terminal_interlock.get("x_reseat_rollback_target", obs.stage_qpos[:6]), dtype=float)
                self._set_state("TERMINAL_INTERLOCK_X_ROLLBACK", obs)
                reason = "progressive_x_rejected_start_physical_rollback"
            elif row.get("accepted"):
                target = seat + self._policy_offset()
                self._set_state("TERMINAL_INTERLOCK_VERIFY", obs)
                self._seat_persistence_s = 0.0
                reason = "progressive_x_advance_verify_physical_interlock"
            elif action == "spatial":
                target = np.array(self._terminal_interlock.get("baseline_unload_target", obs.stage_qpos[:6]), dtype=float)
                self._set_state("TERMINAL_INTERLOCK_SELECT_AXIS", obs)
                reason = "progressive_x_depth_adequate_recompute_spatial_residual"
            elif action == "terminate":
                target = np.array(obs.stage_qpos[:6], dtype=float)
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "progressive_x_under_seated_after_attempts_terminate_neutral"
            else:
                target = np.array(self._terminal_interlock["x_reseat_unload_target"], dtype=float)
                if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.08) or obs.time_s - self._state_enter_time >= 0.35:
                    if self._terminal_all_pins_low(self._terminal_pin_summary(self._safe_sample(obs))):
                        self._set_state("TERMINAL_INTERLOCK_SELECT_AXIS", obs)
                        reason = "progressive_x_no_improvement_recompute_all_low"
                    else:
                        self._set_state("TERMINAL_INTERLOCK_SELECT_AXIS", obs)
                        reason = "progressive_x_no_improvement_recompute_residual_axis"
        elif self.state == "TERMINAL_INTERLOCK_X_ROLLBACK":
            target = np.array(self._terminal_interlock.get("x_reseat_rollback_target", obs.stage_qpos[:6]), dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - self._state_enter_time >= 0.08) or obs.time_s - self._state_enter_time >= 0.45:
                self._finish_terminal_x_rollback(obs)
                action = self._terminal_interlock.get("x_reseat_post_rollback_action", "terminate")
                if action == "continue":
                    self._prepare_next_progressive_x_increment(obs)
                    target = np.array(self._terminal_interlock["x_reseat_load_target"], dtype=float)
                    self._set_state("TERMINAL_INTERLOCK_X_RESEAT_LOAD", obs)
                    reason = "rollback_complete_continue_progressive_x"
                elif action == "spatial":
                    self._set_state("TERMINAL_INTERLOCK_SELECT_AXIS", obs)
                    reason = "rollback_complete_recompute_spatial_residual"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "rollback_complete_under_seated_terminate_neutral"
        elif self.state == "TERMINAL_REGRIP_SETTLE":
            target = self._terminal_regrip_target.copy() if self._terminal_regrip_target is not None else np.array(obs.stage_qpos[:6], dtype=float)
            if obs.time_s - self._state_enter_time >= float(self._terminal_recovery_config().get("terminal_regrip_s", 0.4)):
                self._finish_terminal_regrip(obs)
                self._set_state("TERMINAL_INTERLOCK_X_RESEAT_UNLOAD_OR_VERIFY", obs)
                reason = "terminal_regrip_settled"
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
                if self.controller_name == v40_names.TACTILE_PROBE:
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
        return V40Command(ctrl=ctrl, state=self.state, reason=reason)

    def _terminal_recovery_config(self) -> dict[str, Any]:
        return dict(self.config.get("terminal_interlock_recovery", {}))

    def _survey_config(self) -> dict[str, Any]:
        cfg = {
            "enabled": False,
            "offsets_m": [-0.006, -0.0045, -0.003, -0.0015, 0.0, 0.0015, 0.003, 0.0045, 0.006],
            "throat_offsets_m": [-0.003, -0.0015, 0.0, 0.0015, 0.003],
            "start_retract_m": 0.002,
            "peck_retract_m": 0.002,
            "max_peck_x_m": 0.006,
            "throat_dx_m": 0.008,
            "throat_max_peck_x_m": 0.003,
            "peck_timeout_s": 0.60,
            "move_timeout_s": 0.50,
            "grip_settle_s": 0.20,
            "compliance_x_contact_m": 0.00004,
            "axial_force_delta_n": 0.8,
            "nose_touch_floor_n": 0.003,
            "force_margin_n": 14.0,
            "min_valid_pecks": 7,
            "min_contrast_m": 0.001,
            "min_fit_quality": 0.20,
            "center_bound_m": 0.006,
            "yaw_clamp_deg": 5.0,
            "pitch_clamp_deg": 3.0,
            "aligned_insert_timeout_s": 2.2,
        }
        cfg.update(self.config.get("active_tactile_survey", {}))
        return cfg

    def _survey_enabled(self) -> bool:
        return bool(self._survey_config().get("enabled", False))

    def _start_survey(self, obs: V40Observation, contact: np.ndarray, seat: np.ndarray, source_reason: str) -> None:
        cfg = self._survey_config()
        self._survey_count += 1
        self._survey_attempted = True
        current = np.array(obs.stage_qpos[:6], dtype=float)
        start = current.copy()
        if self._contact_stage_qpos is not None:
            start[0] = float(self._contact_stage_qpos[0]) - float(cfg.get("start_retract_m", 0.002))
        else:
            start[0] = float(contact[0]) - float(cfg.get("start_retract_m", 0.002))
        self._survey = {
            "cycle": self._survey_count,
            "source_reason": source_reason,
            "start_time_s": round(float(obs.time_s), 6),
            "start_target": [float(v) for v in start],
            "base_y": float(current[1]),
            "base_z": float(current[2]),
            "base_roll": float(current[3]),
            "base_pitch": float(current[4]),
            "base_yaw": float(current[5]),
            "seat_target": [float(v) for v in seat],
            "mouth_contact_reference_x": float(self._contact_stage_qpos[0]) if self._contact_stage_qpos is not None else float(contact[0]),
            "profiles": {},
            "fits": {},
            "line_done": False,
        }
        self._set_state("SURVEY_PREP", obs)

    def _survey_baseline_from_obs(self, obs: V40Observation) -> dict[str, Any]:
        return {
            "time_s": float(obs.time_s),
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose_total": float(sum(obs.nose_touch.values())),
            "stage_qpos": np.array(obs.stage_qpos[:6], dtype=float),
        }

    def _survey_contact_signal(self, obs: V40Observation, baseline: dict[str, Any] | None) -> dict[str, Any]:
        cfg = self._survey_config()
        if baseline is None:
            baseline = self._survey_baseline_from_obs(obs)
        force_delta = abs(float(obs.wrist_force[0]) - float(baseline["wrist_force"][0]))
        compliance_delta = abs(float(obs.compliance_qpos[0]) - float(baseline["compliance"][0]))
        nose_total = float(sum(obs.nose_touch.values()))
        nose_delta = max(0.0, nose_total - float(baseline.get("nose_total", 0.0)))
        sample = self._safe_sample(obs)
        reason = None
        if compliance_delta >= float(cfg["compliance_x_contact_m"]):
            reason = "delta_compliance_x"
        elif force_delta >= float(cfg["axial_force_delta_n"]):
            reason = "axial_force_delta"
        elif nose_total >= float(cfg["nose_touch_floor_n"]) or nose_delta >= float(cfg["nose_touch_floor_n"]):
            reason = "nose_touch_floor"
        elif float(sample["delta_force_n"]) >= float(cfg["force_margin_n"]):
            reason = "force_margin"
        return {
            "contact": reason is not None,
            "reason": reason or "none",
            "force_delta_n": force_delta,
            "compliance_delta_m": compliance_delta,
            "nose_total_n": nose_total,
            "nose_delta_n": nose_delta,
            "safe_sample": sample,
        }

    def _survey_line_offsets(self, depth_name: str) -> list[float]:
        cfg = self._survey_config()
        key = "throat_offsets_m" if depth_name == "throat" else "offsets_m"
        return [float(v) for v in cfg.get(key, [])]

    def _prepare_survey_line(self, obs: V40Observation, axis: str, depth_name: str) -> None:
        rec = self._survey
        cfg = self._survey_config()
        offsets = self._survey_line_offsets(depth_name)
        base = np.array(rec["start_target"], dtype=float)
        if depth_name == "throat":
            base[0] = float(rec["mouth_contact_reference_x"]) + float(cfg.get("throat_dx_m", 0.008))
        y_center = float(rec.get("fits", {}).get("Y", {}).get("center_offset", 0.0) or 0.0)
        z_center = float(rec.get("fits", {}).get("Z", {}).get("center_offset", 0.0) or 0.0)
        if axis == "Z":
            base[1] = float(rec["base_y"]) + y_center
        if axis == "Y" and depth_name == "throat":
            base[2] = float(rec["base_z"]) + z_center
        line = {
            "axis": axis,
            "depth_name": depth_name,
            "offsets": offsets,
            "index": 0,
            "substate": "move_start",
            "base_target": [float(v) for v in base],
            "rows": [],
        }
        rec["line"] = line
        rec["line_done"] = False
        self._prepare_current_survey_peck(obs)

    def _prepare_current_survey_peck(self, obs: V40Observation) -> None:
        rec = self._survey
        line = rec["line"]
        axis = line["axis"]
        depth_name = line["depth_name"]
        cfg = self._survey_config()
        offsets = line["offsets"]
        index = int(line["index"])
        offset = float(offsets[index])
        start = np.array(line["base_target"], dtype=float)
        if axis == "Y":
            start[1] = float(rec["base_y"]) + offset
        else:
            start[2] = float(rec["base_z"]) + offset
        if axis == "Z":
            start[1] = float(rec["base_y"]) + float(rec.get("fits", {}).get("Y", {}).get("center_offset", 0.0) or 0.0)
        if axis == "Y" and depth_name == "throat":
            start[2] = float(rec["base_z"]) + float(rec.get("fits", {}).get("Z", {}).get("center_offset", 0.0) or 0.0)
        max_x = float(cfg.get("throat_max_peck_x_m" if depth_name == "throat" else "max_peck_x_m", 0.006))
        load = start.copy()
        load[0] += max_x
        line["peck"] = {
            "offset": offset,
            "start_target": [float(v) for v in start],
            "load_target": [float(v) for v in load],
            "move_start_s": float(obs.time_s),
            "advance_start_s": None,
            "baseline": None,
        }
        rec["peck"] = line["peck"]
        line["substate"] = "move_start"

    def _record_survey_peck(self, obs: V40Observation, contact: dict[str, Any], timeout: bool) -> None:
        rec = self._survey
        line = rec["line"]
        peck = line["peck"]
        start = np.array(peck["start_target"], dtype=float)
        x_stop = max(0.0, float(obs.stage_qpos[0]) - float(start[0]))
        row = {
            "cycle": int(rec["cycle"]),
            "axis": line["axis"],
            "depth_name": line["depth_name"],
            "offset_m": float(peck["offset"]),
            "offset_y_m": float(peck["offset"]) if line["axis"] == "Y" else float(obs.stage_qpos[1] - rec["base_y"]),
            "offset_z_m": float(peck["offset"]) if line["axis"] == "Z" else float(obs.stage_qpos[2] - rec["base_z"]),
            "x_stop_m": x_stop,
            "contact_reason": contact.get("reason", "timeout_no_contact") if not timeout else "timeout_no_contact",
            "contact_detected": bool(contact.get("contact", False)),
            "timeout": bool(timeout),
            "max_force_n": float(contact.get("safe_sample", {}).get("force_peak_n", 0.0)),
            "force_delta_n": float(contact.get("force_delta_n", 0.0)),
            "delta_compliance_x_m": float(contact.get("compliance_delta_m", 0.0)),
            "nose_total_n": float(contact.get("nose_total_n", 0.0)),
            "grip_valid": bool(self._terminal_regrip_ok(obs)),
            "sample_count": max(1, int(round((float(obs.time_s) - float(peck.get("advance_start_s") or obs.time_s)) / float(self.config["simulation"]["control_dt_s"])))),
            "stage_qpos": [float(v) for v in obs.stage_qpos[:6]],
        }
        # A timeout with safe force is a valid open-mouth sample; it means the
        # probe was not blocked within the bounded mouth exploration travel.
        row["profile_valid"] = bool(row["grip_valid"] and row["max_force_n"] < float(self._survey_config().get("force_margin_n", 14.0)) * 1.5)
        line["rows"].append(row)
        self.survey_peck_rows.append(row)

    def _survey_peck_line_step(self, obs: V40Observation, axis: str, next_state: str) -> tuple[np.ndarray, str]:
        rec = self._survey
        line = rec.get("line")
        if not line or line.get("axis") != axis:
            self._prepare_survey_line(obs, axis, depth_name="mouth")
            line = rec["line"]
        peck = line["peck"]
        substate = line["substate"]
        cfg = self._survey_config()
        if substate == "move_start":
            target = np.array(peck["start_target"], dtype=float)
            if (self._stage_converged(obs, target, tol=0.0012) and obs.time_s - float(peck["move_start_s"]) >= 0.04) or obs.time_s - float(peck["move_start_s"]) >= float(cfg["move_timeout_s"]):
                peck["baseline"] = self._survey_baseline_from_obs(obs)
                peck["advance_start_s"] = float(obs.time_s)
                line["substate"] = "advance"
                target = np.array(peck["load_target"], dtype=float)
                return target, f"survey_{axis.lower()}_peck_advance"
            return target, f"survey_{axis.lower()}_peck_move_start"
        if substate == "advance":
            target = np.array(peck["load_target"], dtype=float)
            contact = self._survey_contact_signal(obs, peck.get("baseline"))
            timeout = bool(obs.time_s - float(peck["advance_start_s"]) >= float(cfg["peck_timeout_s"]))
            if contact["contact"] or timeout or self._stage_converged(obs, target, tol=0.0010):
                self._record_survey_peck(obs, contact, timeout or not contact["contact"])
                line["substate"] = "retract"
                line["retract_start_s"] = float(obs.time_s)
                target = np.array(peck["start_target"], dtype=float)
                target[0] -= float(cfg.get("peck_retract_m", 0.002))
                line["retract_target"] = [float(v) for v in target]
                return target, f"survey_{axis.lower()}_peck_retract"
            return target, f"survey_{axis.lower()}_peck_advancing"
        target = np.array(line.get("retract_target", peck["start_target"]), dtype=float)
        if (self._stage_converged(obs, target, tol=0.0015) and obs.time_s - float(line.get("retract_start_s", obs.time_s)) >= 0.04) or obs.time_s - float(line.get("retract_start_s", obs.time_s)) >= float(cfg["move_timeout_s"]):
            line["index"] = int(line["index"]) + 1
            if int(line["index"]) >= len(line["offsets"]):
                self._finish_survey_line(obs)
                if next_state == "SURVEY_Z_LINE":
                    self._prepare_survey_line(obs, "Z", depth_name="mouth")
                    target = np.array(self._survey["peck"]["start_target"], dtype=float)
                self._set_state(next_state, obs)
                return target, f"survey_{axis.lower()}_line_complete"
            self._prepare_current_survey_peck(obs)
            target = np.array(self._survey["peck"]["start_target"], dtype=float)
            return target, f"survey_{axis.lower()}_next_peck"
        return target, f"survey_{axis.lower()}_peck_unload"

    def _finish_survey_line(self, obs: V40Observation) -> None:
        rec = self._survey
        line = rec["line"]
        rows = list(line.get("rows", []))
        points = [(float(row["offset_m"]), float(row["x_stop_m"])) for row in rows if row.get("profile_valid")]
        fit = fit_parabolic_center(points)
        cfg = self._survey_config()
        deepest_index = -1
        if points:
            deepest_index = int(np.argmax([point[1] for point in points]))
        endpoint = bool(deepest_index in {0, len(points) - 1}) if points else True
        contrast = (max([point[1] for point in points]) - min([point[1] for point in points])) if points else 0.0
        valid = bool(
            len(points) >= int(cfg["min_valid_pecks"])
            and not endpoint
            and abs(float(fit.get("center_offset", 0.0))) <= float(cfg["center_bound_m"])
            and contrast >= float(cfg["min_contrast_m"])
            and float(fit.get("fit_quality", 0.0)) >= float(cfg["min_fit_quality"])
            and bool(fit.get("valid", False))
        )
        fit["valid"] = valid
        fit["valid_pecks"] = len(points)
        fit["contrast_m"] = float(contrast)
        fit["endpoint_peak"] = endpoint
        rec.setdefault("profiles", {})[(line["depth_name"], line["axis"])] = rows
        rec.setdefault("fits", {})[line["axis"] if line["depth_name"] == "mouth" else f"throat_{line['axis']}"] = fit
        profile_row = {
            "cycle": int(rec["cycle"]),
            "axis": line["axis"],
            "depth_name": line["depth_name"],
            "measurement_valid": valid,
            "center_offset_m": float(fit.get("center_offset", 0.0)),
            "fit_quality": float(fit.get("fit_quality", 0.0)),
            "curvature": float(fit.get("curvature", 0.0)),
            "peak_x_m": float(fit.get("peak_x", 0.0)),
            "valid_pecks": len(points),
            "total_pecks": len(rows),
            "contrast_m": float(contrast),
            "endpoint_peak": endpoint,
            "points": points,
        }
        if line["axis"] == "Y":
            self.survey_y_profile_rows.append(profile_row)
        else:
            self.survey_z_profile_rows.append(profile_row)
        rec["line_done"] = True

    def _finish_mouth_survey(self, obs: V40Observation) -> None:
        rec = self._survey
        yfit = rec.get("fits", {}).get("Y", {})
        zfit = rec.get("fits", {}).get("Z", {})
        mouth_valid = bool(yfit.get("valid") and zfit.get("valid"))
        rec["mouth_valid"] = mouth_valid
        y0 = float(yfit.get("center_offset", 0.0))
        z0 = float(zfit.get("center_offset", 0.0))
        throat = np.array(rec["start_target"], dtype=float)
        throat[0] = float(rec["mouth_contact_reference_x"]) + float(self._survey_config().get("throat_dx_m", 0.008))
        throat[1] = float(rec["base_y"]) + y0
        throat[2] = float(rec["base_z"]) + z0
        rec["throat_start_target"] = [float(v) for v in throat]
        rec["mouth_center"] = [y0, z0]
        rec["mouth_fit_quality"] = min(float(yfit.get("fit_quality", 0.0)), float(zfit.get("fit_quality", 0.0)))

    def _survey_throat_step(self, obs: V40Observation) -> tuple[np.ndarray, str]:
        rec = self._survey
        line = rec.get("line", {})
        if rec.get("line_done") and line.get("axis") == "Y":
            self._prepare_survey_line(obs, "Z", depth_name="throat")
            target = np.array(rec["peck"]["start_target"], dtype=float)
            return target, "survey_throat_z_line_start"
        if rec.get("line_done") and line.get("axis") == "Z":
            self._set_state("SURVEY_FIT_AXIS", obs)
            return np.array(rec.get("start_target", obs.stage_qpos[:6]), dtype=float), "survey_throat_lines_complete"
        if not line or line.get("depth_name") != "throat":
            self._prepare_survey_line(obs, "Y", depth_name="throat")
        return self._survey_peck_line_step(obs, rec["line"]["axis"], "SURVEY_THROAT_CENTER_MEASURE")

    def _finish_survey_axis_fit(self, obs: V40Observation) -> None:
        rec = self._survey
        y1, z1 = rec.get("mouth_center", [0.0, 0.0])
        y2 = float(rec.get("fits", {}).get("throat_Y", {}).get("center_offset", y1))
        z2 = float(rec.get("fits", {}).get("throat_Z", {}).get("center_offset", z1))
        y_valid = bool(rec.get("fits", {}).get("throat_Y", {}).get("valid", False))
        z_valid = bool(rec.get("fits", {}).get("throat_Z", {}).get("valid", False))
        dx = float(self._survey_config().get("throat_dx_m", 0.008))
        axis_fit = fit_axis_from_two_depth_centers((y1, z1), (y2, z2), dx) if y_valid and z_valid else {
            "valid": False,
            "yaw_estimate_rad": 0.0,
            "pitch_estimate_rad": 0.0,
            "fit_quality": 0.0,
            "reason": "invalid_second_depth_center",
        }
        cfg = self._survey_config()
        axis_fit["yaw_estimate_rad"] = float(np.clip(float(axis_fit.get("yaw_estimate_rad", 0.0)), -np.deg2rad(float(cfg["yaw_clamp_deg"])), np.deg2rad(float(cfg["yaw_clamp_deg"]))))
        axis_fit["pitch_estimate_rad"] = float(np.clip(float(axis_fit.get("pitch_estimate_rad", 0.0)), -np.deg2rad(float(cfg["pitch_clamp_deg"])), np.deg2rad(float(cfg["pitch_clamp_deg"]))))
        combined = combine_pose_estimates(
            {
                "valid": bool(rec.get("mouth_valid", False)),
                "y_center": y1,
                "z_center": z1,
                "y_quality": float(rec.get("fits", {}).get("Y", {}).get("fit_quality", 0.0)),
                "z_quality": float(rec.get("fits", {}).get("Z", {}).get("fit_quality", 0.0)),
            },
            axis_fit,
        )
        rec["axis_fit"] = axis_fit
        rec["pose"] = combined
        self.survey_two_depth_rows.append(
            {
                "cycle": int(rec["cycle"]),
                "center1_m": [float(y1), float(z1)],
                "center2_m": [float(y2), float(z2)],
                "dx_m": dx,
                "valid": bool(axis_fit.get("valid", False)),
                "yaw_estimate_rad": float(axis_fit.get("yaw_estimate_rad", 0.0)),
                "pitch_estimate_rad": float(axis_fit.get("pitch_estimate_rad", 0.0)),
                "fit_quality": float(axis_fit.get("fit_quality", 0.0)),
                "reason": axis_fit.get("reason"),
            }
        )

    def _apply_survey_pose(self, obs: V40Observation) -> np.ndarray:
        rec = self._survey
        pose = rec.get("pose", {})
        center = self._retained_center.copy()
        center[1] = float(pose.get("y0_m", 0.0))
        center[2] = float(pose.get("z0_m", 0.0))
        center[4] = float(pose.get("pitch_rad", 0.0))
        center[5] = float(pose.get("yaw_rad", 0.0))
        self._retained_center = self._clamp_center(center)
        self._survey_completed = bool(pose.get("valid", False))
        row = {
            "cycle": int(rec["cycle"]),
            "time_s": round(float(obs.time_s), 6),
            "measured_y0_m": float(self._retained_center[1]),
            "measured_z0_m": float(self._retained_center[2]),
            "measured_yaw_rad": float(self._retained_center[5]),
            "measured_pitch_rad": float(self._retained_center[4]),
            "survey_valid": bool(pose.get("valid", False)),
            "two_depth_used": bool(pose.get("two_depth_used", False)),
            "center_confidence": float(pose.get("center_confidence", 0.0)),
        }
        self.survey_pose_rows.append(row)
        self.aligned_insertion_rows.append(
            {
                **row,
                "commanded_path_samples": [],
                "final_interlock_result": False,
                "force_peak": None,
                "grip_valid": bool(self._terminal_regrip_ok(obs)),
            }
        )
        target = np.array(obs.stage_qpos[:6], dtype=float)
        target[1] += 0.0
        return target

    def _survey_aligned_insert_target(self, obs: V40Observation, seat: np.ndarray) -> np.ndarray:
        rec = self._survey or {}
        cfg = self._survey_config()
        target = seat + self._policy_offset()
        if obs.time_s - self._state_enter_time >= float(cfg.get("aligned_insert_timeout_s", 2.2)):
            return target
        # Rate limiting already smooths the stage command; record the target path
        # samples used for audit without changing the controller's safety checks.
        if self.aligned_insertion_rows:
            self.aligned_insertion_rows[-1].setdefault("commanded_path_samples", []).append(
                {
                    "time_s": round(float(obs.time_s), 6),
                    "target": [float(v) for v in target],
                    "estimated_pose": rec.get("pose", {}),
                }
            )
            self.aligned_insertion_rows[-1]["force_peak"] = float(self._safe_sample(obs).get("force_peak_n", 0.0))
            self.aligned_insertion_rows[-1]["grip_valid"] = bool(self._terminal_regrip_ok(obs))
        return target

    def _boundary_sweep_config(self) -> dict[str, Any]:
        cfg = {
            "enabled": True,
            "max_cycles": 1,
            "mouth_preload_m": 0.003,
            "max_start_progress_m": 0.006,
            "minimum_remaining_time_s": 4.5,
            "grip_settle_s": 0.25,
            "step_m": 0.00025,
            "max_sweep_m": 0.005,
            "move_timeout_s": 0.45,
            "step_timeout_s": 0.16,
            "min_boundary_motion_m": 0.0015,
            "min_valid_width_m": 0.003,
            "nose_axis_threshold_n": 0.02,
            "compliance_threshold_m": 0.00004,
            "torque_signal_threshold_nm": 0.006,
            "fresh_baseline_max_force_delta_n": 0.05,
            "center_clamp_m": 0.005,
            "persistent_ticks": 2,
        }
        cfg.update(self.config.get("lead_in_boundary_sweep", {}))
        return cfg

    def _leadin_recovery_config(self) -> dict[str, Any]:
        cfg = {
            "enabled": True,
            "max_cycles": 6,
            "unload_x_m": 0.0015,
            "x_dither_m": 0.0010,
            "hold_s": 0.12,
            "minimum_samples": 5,
            "move_timeout_s": 1.2,
            "max_progress_m": 0.028,
            "stall_window_s": 0.18,
            "stall_progress_m": 0.00025,
            "minimum_progress_improvement_m": 0.00015,
            "minimum_centering_response": 0.01,
            "strong_centering_regression": 0.02,
            "force_improvement_n": 0.03,
            "nose_asymmetry_improvement": 0.04,
            "minimum_remaining_time_s": 3.0,
            "translation_scales_m": [0.001, 0.002, 0.0035],
            "yaw_scales_deg": [1.0, 2.0, 4.0],
            "roll_scales_deg": [1.0, 2.0],
            "apply_beta": 0.8,
        }
        cfg.update(self.config.get("leadin_recovery", {}))
        return cfg

    def _boundary_baseline_from_obs(self, obs: V40Observation) -> dict[str, Any]:
        return {
            "time_s": float(obs.time_s),
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": {key: float(obs.nose_touch.get(key, 0.0)) for key in v40_names.NOSE_CHANNELS},
            "stage_qpos": np.array(obs.stage_qpos[:6], dtype=float),
        }

    def _boundary_contact_signal(self, obs: V40Observation, axis: str, baseline: dict[str, Any] | None = None) -> dict[str, float | bool]:
        baseline = baseline or (self._boundary_sweep or {}).get("sweep_baseline")
        if baseline is None:
            baseline = self._boundary_baseline_from_obs(obs)
        force = float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - np.array(baseline["wrist_force"], dtype=float)))
        torque_delta = np.array(obs.wrist_torque, dtype=float) - np.array(baseline["wrist_torque"], dtype=float)
        compliance_delta = np.array(obs.compliance_qpos[:6], dtype=float) - np.array(baseline["compliance"], dtype=float)
        nose = {key: float(obs.nose_touch.get(key, 0.0)) for key in v40_names.NOSE_CHANNELS}
        nose_base = baseline.get("nose", {})
        delta_nose = {key: float(nose[key] - float(nose_base.get(key, 0.0))) for key in v40_names.NOSE_CHANNELS}
        if axis == "Y":
            nose_axis = abs(delta_nose["left"] - delta_nose["right"])
            torque = abs(float(torque_delta[2]))
            compliance = abs(float(compliance_delta[1]))
        else:
            nose_axis = abs(delta_nose["top"] - delta_nose["bottom"])
            torque = abs(float(torque_delta[1]))
            compliance = abs(float(compliance_delta[2]))
        cfg = self._boundary_sweep_config()
        nose_hit = nose_axis >= float(cfg.get("nose_axis_threshold_n", 0.02))
        compliance_hit = compliance >= float(cfg.get("compliance_threshold_m", 0.00004))
        torque_hit = torque >= float(cfg.get("torque_signal_threshold_nm", 0.006))
        contact = bool(nose_hit or compliance_hit or torque_hit)
        nose_total = sum(nose.values())
        score = nose_axis + 120.0 * compliance + 0.75 * torque
        contact = bool(
            nose_hit
            or compliance_hit
            or torque_hit
        )
        return {
            "score": float(score),
            "primary_touch_n": float(nose_axis),
            "nose_axis_signal_n": float(nose_axis),
            "nose_total_n": float(nose_total),
            "force_n": float(force),
            "torque_nm": float(torque),
            "compliance_m": float(compliance),
            "nose_hit": bool(nose_hit),
            "compliance_hit": bool(compliance_hit),
            "torque_hit": bool(torque_hit),
            "uses_total_force_as_primary": False,
            "baseline_age_s": round(float(obs.time_s) - float(baseline.get("time_s", obs.time_s)), 6),
            "contact": bool(contact),
            "grip_valid": bool(self._terminal_regrip_ok(obs)),
            "force_safe": bool(force <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))),
        }

    def _mouth_boundary_sweep_needed(self, obs: V40Observation) -> bool:
        cfg = self._boundary_sweep_config()
        if not bool(cfg.get("enabled", True)):
            return False
        if self.controller_name != v40_names.TACTILE_PROBE or self._contact_stage_qpos is None:
            return False
        if self._boundary_sweep_count >= int(cfg.get("max_cycles", 1)):
            return False
        if self._remaining_episode_time_s(obs) < float(cfg.get("minimum_remaining_time_s", 4.5)):
            return False
        if not self._terminal_regrip_ok(obs):
            return False
        progress = self._estimated_progress_m(obs)
        return bool(progress <= float(cfg.get("max_start_progress_m", 0.006)))

    def _lead_in_boundary_sweep_needed(self, obs: V40Observation) -> bool:
        return False

    def _start_boundary_sweep(self, obs: V40Observation, seat: np.ndarray, source_reason: str) -> None:
        self._boundary_sweep_count += 1
        current = np.array(obs.stage_qpos[:6], dtype=float)
        sample = self._safe_sample(obs)
        cfg = self._boundary_sweep_config()
        hold_target = current.copy()
        if self._contact_stage_qpos is not None:
            hold_target[0] = float(self._contact_stage_qpos[0]) + float(cfg.get("mouth_preload_m", 0.003))
        retained_before = [float(v) for v in self._retained_center]
        self._boundary_sweep = {
            "cycle": self._boundary_sweep_count,
            "source_reason": source_reason,
            "start_time_s": round(float(obs.time_s), 6),
            "seat_target": [float(v) for v in (seat + self._policy_offset())],
            "hold_target": [float(v) for v in hold_target],
            "retained_center_before": retained_before,
            "retained_center_initial": retained_before,
            "mouth_preload_progress_m": float(self._estimated_progress_m(obs)),
            "fresh_baseline_captured": False,
            "start_sample": sample,
            "axes": [],
            "corrections": {"Y": 0.0, "Z": 0.0},
            "valid_widths": {},
        }
        self.boundary_grip_event_rows.append(
            {
                "case_time_s": round(float(obs.time_s), 6),
                "cycle": self._boundary_sweep_count,
                "event": "mouth_boundary_sweep_start",
                "active_fingers": int(self._active_fingers(obs)),
                "thumb_touch_n": float(obs.fingertip_touch.get("thumb", 0.0)),
                "grip_valid": bool(self._terminal_regrip_ok(obs)),
                "force_n": float(sample.get("delta_force_n", 0.0)),
                "accepted": bool(self._terminal_regrip_ok(obs)),
            }
        )
        self._set_state("MOUTH_BOUNDARY_PREP", obs)

    def _prepare_boundary_axis(self, obs: V40Observation, axis: str) -> None:
        rec = self._boundary_sweep
        cfg = self._boundary_sweep_config()
        current = np.array(obs.stage_qpos[:6], dtype=float)
        index = 1 if axis == "Y" else 2
        step = float(cfg.get("step_m", 0.00025))
        max_sweep = float(cfg.get("max_sweep_m", 0.005))
        start = current.copy()
        axis_rec = {
            "axis": axis,
            "start_target": [float(v) for v in start],
            "start_qpos": [float(v) for v in current],
            "index": index,
            "step_m": step,
            "max_sweep_m": max_sweep,
            "positive": {
                "target": [float(v) for v in self._boundary_target(start, index, step)],
                "limit": float(start[index] + max_sweep),
                "started_s": float(obs.time_s),
                "baseline": self._boundary_baseline_from_obs(obs),
                "contact_ticks": 0,
            },
            "negative": {
                "target": [float(v) for v in self._boundary_target(start, index, -step)],
                "limit": float(start[index] - max_sweep),
                "started_s": float(obs.time_s),
                "baseline": None,
                "contact_ticks": 0,
            },
        }
        rec["sweep_baseline"] = axis_rec["positive"]["baseline"]
        rec["fresh_baseline_captured"] = True
        rec["fresh_baseline_time_s"] = round(float(obs.time_s), 6)
        axis_rec["pos_target"] = axis_rec["positive"]["target"]
        axis_rec["neg_target"] = axis_rec["negative"]["target"]
        rec[axis] = axis_rec
        if axis not in rec["axes"]:
            rec["axes"].append(axis)

    def _refresh_boundary_direction_baseline(self, obs: V40Observation, axis: str, direction_name: str) -> None:
        rec = self._boundary_sweep[axis][direction_name]
        baseline = self._boundary_baseline_from_obs(obs)
        rec["baseline"] = baseline
        rec["started_s"] = float(obs.time_s)
        rec["contact_ticks"] = 0
        self._boundary_sweep["sweep_baseline"] = baseline
        self._boundary_sweep["fresh_baseline_captured"] = True
        self._boundary_sweep["fresh_baseline_time_s"] = round(float(obs.time_s), 6)

    def _boundary_target(self, base: np.ndarray, index: int, delta: float) -> np.ndarray:
        target = np.array(base, dtype=float)
        target[index] += float(delta)
        return target

    def _boundary_axis_step(self, obs: V40Observation, axis: str, direction_name: str, next_state: str) -> tuple[np.ndarray, str]:
        rec = self._boundary_sweep[axis][direction_name]
        axis_rec = self._boundary_sweep[axis]
        cfg = self._boundary_sweep_config()
        index = int(axis_rec["index"])
        sign = 1.0 if direction_name == "positive" else -1.0
        target = np.array(rec["target"], dtype=float)
        start_qpos = np.array(axis_rec["start_qpos"], dtype=float)
        if rec.get("baseline") is None:
            rec["baseline"] = self._boundary_baseline_from_obs(obs)
        signal = self._boundary_contact_signal(obs, axis, rec.get("baseline"))
        motion = sign * (float(obs.stage_qpos[index]) - float(start_qpos[index]))
        min_motion = float(cfg.get("min_boundary_motion_m", 0.0015))
        if bool(signal["contact"]) and bool(signal["grip_valid"]) and bool(signal["force_safe"]):
            rec["contact_ticks"] = int(rec.get("contact_ticks", 0)) + 1
        else:
            rec["contact_ticks"] = 0
        at_target = self._stage_converged(obs, target, tol=0.0010) or obs.time_s - float(rec.get("last_step_s", rec.get("started_s", self._state_enter_time))) >= float(cfg.get("step_timeout_s", 0.16))
        reached_limit = sign * (float(target[index]) - float(start_qpos[index])) >= float(axis_rec["max_sweep_m"]) - 1e-9
        if int(rec.get("contact_ticks", 0)) >= int(cfg.get("persistent_ticks", 2)) and motion >= min_motion:
            rec.update(
                {
                    "found": True,
                    "boundary": float(obs.stage_qpos[index]),
                    "boundary_qpos": [float(v) for v in obs.stage_qpos[:6]],
                    "contact_signal": {key: (bool(value) if isinstance(value, bool) else float(value)) for key, value in signal.items()},
                    "motion_m": float(motion),
                }
            )
            self._set_state(next_state, obs)
            return np.array(axis_rec["start_target"], dtype=float), f"mouth_boundary_{axis.lower()}_{direction_name}_found"
        if at_target:
            if reached_limit:
                rec.update(
                    {
                        "found": False,
                        "boundary": None,
                        "boundary_qpos": [float(v) for v in obs.stage_qpos[:6]],
                        "contact_signal": {key: (bool(value) if isinstance(value, bool) else float(value)) for key, value in signal.items()},
                        "motion_m": float(motion),
                    }
                )
                self._set_state(next_state, obs)
                return np.array(axis_rec["start_target"], dtype=float), f"mouth_boundary_{axis.lower()}_{direction_name}_limit_no_contact"
            next_target = target.copy()
            next_target[index] += sign * float(axis_rec["step_m"])
            if sign > 0:
                next_target[index] = min(float(next_target[index]), float(rec["limit"]))
            else:
                next_target[index] = max(float(next_target[index]), float(rec["limit"]))
            rec["target"] = [float(v) for v in next_target]
            rec["last_step_s"] = float(obs.time_s)
            target = next_target
        return target, f"mouth_boundary_{axis.lower()}_{direction_name}_sweep"

    def _finish_boundary_axis(self, obs: V40Observation, axis: str) -> np.ndarray:
        axis_rec = self._boundary_sweep[axis]
        if axis_rec.get("finished"):
            return np.array(axis_rec.get("center_target", axis_rec["start_target"]), dtype=float)
        cfg = self._boundary_sweep_config()
        index = int(axis_rec["index"])
        start = np.array(axis_rec["start_target"], dtype=float)
        pos = axis_rec["positive"]
        neg = axis_rec["negative"]
        both = bool(pos.get("found") and neg.get("found"))
        target = start.copy()
        correction = 0.0
        center = None
        accepted = False
        width = None
        measurement_valid = False
        if both:
            center = 0.5 * (float(pos["boundary"]) + float(neg["boundary"]))
            width = abs(float(pos["boundary"]) - float(neg["boundary"]))
            measurement_valid = bool(width >= float(cfg.get("min_valid_width_m", 0.003)))
            correction = float(np.clip(center - float(start[index]), -float(cfg.get("center_clamp_m", 0.005)), float(cfg.get("center_clamp_m", 0.005))))
            target[index] = float(start[index]) + correction
            accepted = bool(measurement_valid and self._terminal_regrip_ok(obs) and self._boundary_contact_signal(obs, axis, self._boundary_sweep.get("sweep_baseline"))["force_safe"])
            if accepted:
                self._retained_center[index] = float(np.clip(self._retained_center[index] + correction, -float(cfg.get("center_clamp_m", 0.005)), float(cfg.get("center_clamp_m", 0.005))))
                self._boundary_sweep["corrections"][axis] = float(correction)
                self._boundary_sweep["valid_widths"][axis] = float(width)
        row = {
            "case_time_s": round(float(obs.time_s), 6),
            "cycle": int(self._boundary_sweep.get("cycle", 0)),
            f"{axis.lower()}_start": float(start[index]),
            f"{axis.lower()}_pos_boundary": pos.get("boundary"),
            f"{axis.lower()}_neg_boundary": neg.get("boundary"),
            f"width_{axis.lower()}": float(width) if width is not None else None,
            f"{axis.lower()}_center": center,
            f"correction_{axis.lower()}": float(correction),
            "contact_signal_positive": pos.get("contact_signal"),
            "contact_signal_negative": neg.get("contact_signal"),
            "force_peak": max(float((pos.get("contact_signal") or {}).get("force_n", 0.0)), float((neg.get("contact_signal") or {}).get("force_n", 0.0))),
            "grip_valid": bool(self._terminal_regrip_ok(obs)),
            "both_boundaries_found": both,
            "measurement_valid": bool(measurement_valid),
            "fresh_baseline": bool(self._boundary_sweep.get("fresh_baseline_captured", False)),
            "min_boundary_motion_m": float(cfg.get("min_boundary_motion_m", 0.0015)),
            "accepted": accepted,
            "retained_center_before": self._boundary_sweep.get("retained_center_before"),
            "retained_center_after": [float(v) for v in self._retained_center],
            "reason": "measured_mouth_midpoint_commit" if accepted else ("invalid_mouth_width" if both else "boundary_not_observed"),
        }
        if axis == "Y":
            self.boundary_y_sweep_rows.append(row)
        else:
            self.boundary_z_sweep_rows.append(row)
        axis_rec["center_target"] = [float(v) for v in target]
        axis_rec["finished"] = True
        return target

    def _finish_boundary_sweep(self, obs: V40Observation) -> None:
        rec = self._boundary_sweep or {}
        corrections = rec.get("corrections", {})
        widths = rec.get("valid_widths", {})
        accepted = bool(widths)
        if accepted:
            self.boundary_center_commit_rows.append(
                {
                    "case_time_s": round(float(obs.time_s), 6),
                    "cycle": int(rec.get("cycle", 0)),
                    "retained_center_before": rec.get("retained_center_initial", rec.get("retained_center_before")),
                    "correction_y": float(corrections.get("Y", 0.0)),
                    "correction_z": float(corrections.get("Z", 0.0)),
                    "retained_center_after": [float(v) for v in self._retained_center],
                    "width_y": widths.get("Y"),
                    "width_z": widths.get("Z"),
                    "fresh_baseline": bool(rec.get("fresh_baseline_captured", False)),
                    "force_safe": bool(self._boundary_contact_signal(obs, "Y", rec.get("sweep_baseline"))["force_safe"]),
                    "grip_valid": bool(self._terminal_regrip_ok(obs)),
                    "accepted": True,
                    "reason": "mouth_center_commit_from_valid_width",
                }
            )
        self.boundary_grip_event_rows.append(
            {
                "case_time_s": round(float(obs.time_s), 6),
                "cycle": int(rec.get("cycle", 0)),
                "event": "mouth_boundary_sweep_finish",
                "active_fingers": int(self._active_fingers(obs)),
                "thumb_touch_n": float(obs.fingertip_touch.get("thumb", 0.0)),
                "grip_valid": bool(self._terminal_regrip_ok(obs)),
                "force_n": float(self._safe_sample(obs).get("delta_force_n", 0.0)),
                "accepted": accepted,
            }
        )

    def _mouth_boundary_sweep_succeeded(self) -> bool:
        return any(bool(row.get("accepted")) for row in self.boundary_center_commit_rows)

    def _throat_sweep_config(self) -> dict[str, Any]:
        cfg = {
            "enabled": False,
            "mode": "measure",
            "commit_enabled": False,
            "depths_m": [0.027, 0.031],
            "progress_trigger_m": 0.026,
            "verification_forward_m": 0.004,
            "verification_center_tolerance_m": 0.0006,
            "step_m": 0.00025,
            "max_sweep_m": 0.004,
            "move_timeout_s": 0.50,
            "step_timeout_s": 0.14,
            "grip_settle_s": 0.16,
            "min_boundary_motion_m": 0.0009,
            "min_valid_width_m": 0.0018,
            "max_valid_width_m": 0.0045,
            "center_clamp_m": 0.005,
            "angle_compensation_deg": 1.5,
            "angle_clamp_deg": 5.0,
            "nose_side_threshold_n": 0.012,
            "nose_axis_threshold_n": 0.018,
            "compliance_threshold_m": 0.000025,
            "torque_signal_threshold_nm": 0.004,
            "persistent_ticks": 1,
            "minimum_remaining_time_s": 5.5,
            "measure_resume_progress_m": 0.030,
            "nominal_window_centers_m": {},
        }
        cfg.update(self.config.get("throat_bilateral_sweep", {}))
        return cfg

    def _throat_nominal_center(self, depth_index: int, axis: str) -> list[float] | None:
        centers = self._throat_sweep_config().get("nominal_window_centers_m", {}) or {}
        for key in (str(depth_index), f"depth_{depth_index}"):
            rec = centers.get(key, {}) if isinstance(centers, dict) else {}
            value = rec.get(axis) if isinstance(rec, dict) else None
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                return [float(value[0]), float(value[1])]
        flat_key = f"{depth_index}:{axis}"
        value = centers.get(flat_key) if isinstance(centers, dict) else None
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return [float(value[0]), float(value[1])]
        return None

    def _throat_sweep_needed(self, obs: V40Observation) -> bool:
        cfg = self._throat_sweep_config()
        if not bool(cfg.get("enabled", False)):
            return False
        if self.controller_name != v40_names.TACTILE_PROBE or self._contact_stage_qpos is None:
            return False
        if self._throat_sweep_attempted or self._throat_sweep is not None:
            return False
        if self._remaining_episode_time_s(obs) < float(cfg.get("minimum_remaining_time_s", 5.5)):
            return False
        if not self._terminal_regrip_ok(obs):
            return False
        return bool(self._estimated_progress_m(obs) >= float(cfg.get("progress_trigger_m", 0.026)))

    def _start_throat_sweep(
        self,
        obs: V40Observation,
        seat: np.ndarray,
        source_reason: str,
        *,
        verification: bool = False,
        rollback_center: list[float] | None = None,
        reference_centers: dict[str, list[float]] | None = None,
    ) -> None:
        self._throat_sweep_count += 1
        self._throat_sweep_attempted = True
        cfg = self._throat_sweep_config()
        current = np.array(obs.stage_qpos[:6], dtype=float)
        depths = [float(v) for v in cfg.get("depths_m", [0.027, 0.031])]
        if verification:
            depths = [depth + float(cfg.get("verification_forward_m", 0.004)) for depth in depths]
        first_depth = depths[0]
        hold = current.copy()
        hold[0] = float(self._contact_stage_qpos[0]) + first_depth
        sequence = []
        for depth_index, depth in enumerate(depths):
            for axis in ("Y", "Z"):
                sequence.append({"depth_index": depth_index, "depth_m": float(depth), "axis": axis})
        self._throat_sweep = {
            "cycle": self._throat_sweep_count,
            "source_reason": source_reason,
            "mode": str(cfg.get("mode", "measure")),
            "verification": bool(verification),
            "start_time_s": round(float(obs.time_s), 6),
            "seat_target": [float(v) for v in (seat + self._policy_offset())],
            "hold_target": [float(v) for v in hold],
            "sequence": sequence,
            "sequence_index": 0,
            "items": [],
            "retained_center_before": [float(v) for v in self._retained_center],
            "rollback_center": rollback_center,
            "reference_centers": reference_centers or {},
        }
        self._set_state("THROAT_SWEEP_PREP", obs)

    def _throat_contact_signal(self, obs: V40Observation, axis: str, direction_name: str, baseline: dict[str, Any] | None = None) -> dict[str, Any]:
        baseline = baseline or self._boundary_baseline_from_obs(obs)
        force = float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - np.array(baseline["wrist_force"], dtype=float)))
        torque_delta = np.array(obs.wrist_torque, dtype=float) - np.array(baseline["wrist_torque"], dtype=float)
        compliance_delta = np.array(obs.compliance_qpos[:6], dtype=float) - np.array(baseline["compliance"], dtype=float)
        nose = {key: float(obs.nose_touch.get(key, 0.0)) for key in v40_names.NOSE_CHANNELS}
        nose_base = baseline.get("nose", {})
        delta_nose = {key: float(nose[key] - float(nose_base.get(key, 0.0))) for key in v40_names.NOSE_CHANNELS}
        if axis == "Y":
            primary = "right" if direction_name == "positive" else "left"
            opposite = "left" if primary == "right" else "right"
            axis_signal = abs(delta_nose["left"] - delta_nose["right"])
            torque = abs(float(torque_delta[2]))
            compliance = abs(float(compliance_delta[1]))
        else:
            primary = "top" if direction_name == "positive" else "bottom"
            opposite = "bottom" if primary == "top" else "top"
            axis_signal = abs(delta_nose["top"] - delta_nose["bottom"])
            torque = abs(float(torque_delta[1]))
            compliance = abs(float(compliance_delta[2]))
        cfg = self._throat_sweep_config()
        primary_delta = float(delta_nose.get(primary, 0.0))
        opposite_delta = float(delta_nose.get(opposite, 0.0))
        side_hit = primary_delta >= float(cfg.get("nose_side_threshold_n", 0.012))
        axis_hit = axis_signal >= float(cfg.get("nose_axis_threshold_n", 0.018))
        compliance_hit = compliance >= float(cfg.get("compliance_threshold_m", 0.000025))
        torque_hit = torque >= float(cfg.get("torque_signal_threshold_nm", 0.004))
        contact = bool(side_hit or axis_hit or compliance_hit or torque_hit)
        return {
            "contact": contact,
            "side_specific_channel": primary,
            "primary_side_delta_n": primary_delta,
            "opposite_side_delta_n": opposite_delta,
            "nose_axis_signal_n": float(axis_signal),
            "torque_nm": float(torque),
            "compliance_m": float(compliance),
            "force_n": float(force),
            "side_hit": bool(side_hit),
            "axis_hit": bool(axis_hit),
            "compliance_hit": bool(compliance_hit),
            "torque_hit": bool(torque_hit),
            "grip_valid": bool(self._terminal_regrip_ok(obs)),
            "force_safe": bool(force <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))),
        }

    def _prepare_throat_sweep_item(self, obs: V40Observation) -> None:
        rec = self._throat_sweep
        cfg = self._throat_sweep_config()
        item = rec["sequence"][int(rec.get("sequence_index", 0))]
        axis = str(item["axis"])
        index = 1 if axis == "Y" else 2
        base = np.array(obs.stage_qpos[:6], dtype=float)
        base[0] = float(self._contact_stage_qpos[0]) + float(item["depth_m"])
        step = float(cfg.get("step_m", 0.00025))
        max_sweep = float(cfg.get("max_sweep_m", 0.004))
        axis_rec = {
            **item,
            "index": index,
            "start_target": [float(v) for v in base],
            "start_qpos": [float(v) for v in obs.stage_qpos[:6]],
            "step_m": step,
            "max_sweep_m": max_sweep,
            "positive": {
                "target": [float(v) for v in self._boundary_target(base, index, step)],
                "limit": float(base[index] + max_sweep),
                "started_s": float(obs.time_s),
                "baseline": self._boundary_baseline_from_obs(obs),
                "contact_ticks": 0,
            },
            "negative": {
                "target": [float(v) for v in self._boundary_target(base, index, -step)],
                "limit": float(base[index] - max_sweep),
                "started_s": float(obs.time_s),
                "baseline": None,
                "contact_ticks": 0,
            },
        }
        rec["current"] = axis_rec
        rec["hold_target"] = [float(v) for v in base]

    def _refresh_throat_direction_baseline(self, obs: V40Observation, direction_name: str) -> None:
        rec = self._throat_sweep["current"][direction_name]
        rec["baseline"] = self._boundary_baseline_from_obs(obs)
        rec["started_s"] = float(obs.time_s)
        rec["contact_ticks"] = 0

    def _throat_sweep_step(self, obs: V40Observation, direction_name: str, next_state: str) -> tuple[np.ndarray, str]:
        axis_rec = self._throat_sweep["current"]
        rec = axis_rec[direction_name]
        cfg = self._throat_sweep_config()
        axis = str(axis_rec["axis"])
        index = int(axis_rec["index"])
        sign = 1.0 if direction_name == "positive" else -1.0
        target = np.array(rec["target"], dtype=float)
        start_qpos = np.array(axis_rec["start_target"], dtype=float)
        if rec.get("baseline") is None:
            rec["baseline"] = self._boundary_baseline_from_obs(obs)
        signal = self._throat_contact_signal(obs, axis, direction_name, rec.get("baseline"))
        motion = sign * (float(obs.stage_qpos[index]) - float(start_qpos[index]))
        if bool(signal["contact"]) and bool(signal["grip_valid"]) and bool(signal["force_safe"]):
            rec["contact_ticks"] = int(rec.get("contact_ticks", 0)) + 1
        else:
            rec["contact_ticks"] = 0
        at_target = self._stage_converged(obs, target, tol=0.0010) or obs.time_s - float(rec.get("last_step_s", rec.get("started_s", self._state_enter_time))) >= float(cfg.get("step_timeout_s", 0.14))
        reached_limit = sign * (float(target[index]) - float(start_qpos[index])) >= float(axis_rec["max_sweep_m"]) - 1e-9
        if int(rec.get("contact_ticks", 0)) >= int(cfg.get("persistent_ticks", 1)) and motion >= float(cfg.get("min_boundary_motion_m", 0.0005)):
            rec.update(
                {
                    "found": True,
                    "boundary": float(obs.stage_qpos[index]),
                    "boundary_qpos": [float(v) for v in obs.stage_qpos[:6]],
                    "contact_signal": {key: (bool(value) if isinstance(value, bool) else float(value) if isinstance(value, (int, float, np.floating)) else value) for key, value in signal.items()},
                    "motion_m": float(motion),
                }
            )
            self._set_state(next_state, obs)
            return np.array(axis_rec["start_target"], dtype=float), f"throat_{axis.lower()}_{direction_name}_boundary_found"
        if at_target:
            if reached_limit:
                rec.update(
                    {
                        "found": False,
                        "boundary": None,
                        "boundary_qpos": [float(v) for v in obs.stage_qpos[:6]],
                        "contact_signal": {key: (bool(value) if isinstance(value, bool) else float(value) if isinstance(value, (int, float, np.floating)) else value) for key, value in signal.items()},
                        "motion_m": float(motion),
                    }
                )
                self._set_state(next_state, obs)
                return np.array(axis_rec["start_target"], dtype=float), f"throat_{axis.lower()}_{direction_name}_limit_no_contact"
            next_target = target.copy()
            next_target[index] += sign * float(axis_rec["step_m"])
            if sign > 0:
                next_target[index] = min(float(next_target[index]), float(rec["limit"]))
            else:
                next_target[index] = max(float(next_target[index]), float(rec["limit"]))
            rec["target"] = [float(v) for v in next_target]
            rec["last_step_s"] = float(obs.time_s)
            target = next_target
        return target, f"throat_{axis.lower()}_{direction_name}_sweep"

    def _finish_throat_sweep_item(self, obs: V40Observation) -> np.ndarray:
        rec = self._throat_sweep
        axis_rec = rec["current"]
        if axis_rec.get("finished"):
            return np.array(axis_rec["start_target"], dtype=float)
        cfg = self._throat_sweep_config()
        axis = str(axis_rec["axis"])
        index = int(axis_rec["index"])
        start = np.array(axis_rec["start_target"], dtype=float)
        pos = axis_rec["positive"]
        neg = axis_rec["negative"]
        both = bool(pos.get("found") and neg.get("found"))
        width = None
        center = None
        center_abs = [float(start[1]), float(start[2])]
        valid = False
        reason = "missing_bilateral_boundary"
        if both:
            width = abs(float(pos["boundary"]) - float(neg["boundary"]))
            center = 0.5 * (float(pos["boundary"]) + float(neg["boundary"]))
            center_abs[0 if axis == "Y" else 1] = float(center)
            if width < float(cfg.get("min_valid_width_m", 0.0018)) or width > float(cfg.get("max_valid_width_m", 0.0045)):
                reason = "width_outside_throat_window"
            else:
                valid = True
                reason = "valid_throat_window"
        c_nom = self._throat_nominal_center(int(axis_rec["depth_index"]), axis)
        submitted = [0.0, 0.0]
        if bool(cfg.get("commit_enabled", False)) and c_nom is not None and valid and not bool(rec.get("verification", False)):
            component = float(center_abs[0 if axis == "Y" else 1]) - float(c_nom[0 if axis == "Y" else 1])
            submitted[0 if axis == "Y" else 1] = float(np.clip(component, -float(cfg.get("center_clamp_m", 0.005)), float(cfg.get("center_clamp_m", 0.005))))
        row = {
            "case_time_s": round(float(obs.time_s), 6),
            "cycle": int(rec.get("cycle", 0)),
            "mode": rec.get("mode"),
            "verification": bool(rec.get("verification", False)),
            "depth_index": int(axis_rec["depth_index"]),
            "depth_m": float(axis_rec["depth_m"]),
            "axis": axis,
            "scan_base_stage_yz": [float(start[1]), float(start[2])],
            "positive_boundary_abs_stage": pos.get("boundary"),
            "negative_boundary_abs_stage": neg.get("boundary"),
            "left_or_lower_boundary_abs_stage": neg.get("boundary"),
            "right_or_upper_boundary_abs_stage": pos.get("boundary"),
            "window_width_mm": round(float(width) * 1000.0, 6) if width is not None else None,
            "window_center_abs_stage_yz": [float(center_abs[0]), float(center_abs[1])],
            "nominal_window_center_abs_stage_yz": c_nom,
            "submitted_retained_delta_yz": submitted,
            "valid": bool(valid),
            "valid_reason": reason,
            "contact_signal_positive": pos.get("contact_signal"),
            "contact_signal_negative": neg.get("contact_signal"),
            "force_peak_n": max(float((pos.get("contact_signal") or {}).get("force_n", 0.0)), float((neg.get("contact_signal") or {}).get("force_n", 0.0))),
            "grip_valid": bool(self._terminal_regrip_ok(obs)),
        }
        self.throat_sweep_rows.append(row)
        rec.setdefault("items", []).append(row)
        axis_rec["finished"] = True
        return np.array(axis_rec["start_target"], dtype=float)

    def _advance_or_finish_throat_sweep(self, obs: V40Observation, seat: np.ndarray) -> np.ndarray:
        rec = self._throat_sweep or {}
        next_index = int(rec.get("sequence_index", 0)) + 1
        if next_index < len(rec.get("sequence", [])):
            rec["sequence_index"] = next_index
            item = rec["sequence"][next_index]
            target = np.array(obs.stage_qpos[:6], dtype=float)
            target[0] = float(self._contact_stage_qpos[0]) + float(item["depth_m"])
            rec["hold_target"] = [float(v) for v in target]
            self._set_state("THROAT_SWEEP_PREP", obs)
            return target
        return self._finish_throat_sweep(obs, seat)

    def _finish_throat_sweep(self, obs: V40Observation, seat: np.ndarray) -> np.ndarray:
        rec = self._throat_sweep or {}
        cfg = self._throat_sweep_config()
        valid_rows = [row for row in rec.get("items", []) if row.get("valid")]
        center_by_key = {f"{row.get('depth_index')}:{row.get('axis')}": row.get("window_center_abs_stage_yz") for row in valid_rows}
        commit_enabled = bool(cfg.get("commit_enabled", False)) and not bool(rec.get("verification", False))
        delta_y_values: list[float] = []
        delta_z_values: list[float] = []
        for row in valid_rows:
            c_nom = row.get("nominal_window_center_abs_stage_yz")
            center = row.get("window_center_abs_stage_yz")
            if not isinstance(c_nom, list) or not isinstance(center, list):
                continue
            if row.get("axis") == "Y":
                delta_y_values.append(float(center[0]) - float(c_nom[0]))
            elif row.get("axis") == "Z":
                delta_z_values.append(float(center[1]) - float(c_nom[1]))
        delta_y = float(np.median(delta_y_values)) if delta_y_values else 0.0
        delta_z = float(np.median(delta_z_values)) if delta_z_values else 0.0
        clamp = float(cfg.get("center_clamp_m", 0.005))
        delta_y = float(np.clip(delta_y, -clamp, clamp))
        delta_z = float(np.clip(delta_z, -clamp, clamp))
        commit_active = bool(commit_enabled and valid_rows)
        rollback_center = [float(v) for v in self._retained_center]
        yaw_rad = 0.0
        pitch_rad = 0.0
        if "0:Y" in center_by_key and "1:Y" in center_by_key:
            y0 = float(center_by_key["0:Y"][0])
            y1 = float(center_by_key["1:Y"][0])
            dx = float(cfg.get("depths_m", [0.027, 0.031])[1]) - float(cfg.get("depths_m", [0.027, 0.031])[0])
            if abs(dx) > 1e-9:
                yaw_rad = float(np.arctan2(y1 - y0, dx))
        if "0:Z" in center_by_key and "1:Z" in center_by_key:
            z0 = float(center_by_key["0:Z"][1])
            z1 = float(center_by_key["1:Z"][1])
            dx = float(cfg.get("depths_m", [0.027, 0.031])[1]) - float(cfg.get("depths_m", [0.027, 0.031])[0])
            if abs(dx) > 1e-9:
                pitch_rad = -float(np.arctan2(z1 - z0, dx))
        angle_threshold = np.deg2rad(float(cfg.get("angle_compensation_deg", 1.5)))
        angle_clamp = np.deg2rad(float(cfg.get("angle_clamp_deg", 5.0)))
        applied_yaw = float(np.clip(yaw_rad, -angle_clamp, angle_clamp)) if abs(yaw_rad) > angle_threshold else 0.0
        applied_pitch = float(np.clip(pitch_rad, -angle_clamp, angle_clamp)) if abs(pitch_rad) > angle_threshold else 0.0
        verification_pass = None
        if bool(rec.get("verification", False)):
            tol = float(cfg.get("verification_center_tolerance_m", 0.0006))
            drifts = []
            for row in valid_rows:
                c_nom = row.get("nominal_window_center_abs_stage_yz")
                center = row.get("window_center_abs_stage_yz")
                if isinstance(c_nom, list) and isinstance(center, list):
                    idx = 0 if row.get("axis") == "Y" else 1
                    drifts.append(abs(float(center[idx]) - float(c_nom[idx])))
            verification_pass = bool(drifts and max(drifts) <= tol)
            if not verification_pass and isinstance(rec.get("rollback_center"), list):
                self._retained_center[:] = np.array(rec["rollback_center"], dtype=float)
        elif commit_active:
            self._retained_center[1] = float(np.clip(self._retained_center[1] + delta_y, -clamp, clamp))
            self._retained_center[2] = float(np.clip(self._retained_center[2] + delta_z, -clamp, clamp))
            self._retained_center[4] = float(np.clip(self._retained_center[4] + applied_pitch, -angle_clamp, angle_clamp))
            self._retained_center[5] = float(np.clip(self._retained_center[5] + applied_yaw, -angle_clamp, angle_clamp))
        self.throat_center_commit_rows.append(
            {
                "case_time_s": round(float(obs.time_s), 6),
                "cycle": int(rec.get("cycle", 0)),
                "verification": bool(rec.get("verification", False)),
                "retained_center_before": rec.get("retained_center_before"),
                "submitted_retained_delta_yz": [float(delta_y), float(delta_z)] if commit_active else [0.0, 0.0],
                "applied_pitch_deg": round(float(np.rad2deg(applied_pitch)), 6),
                "applied_yaw_deg": round(float(np.rad2deg(applied_yaw)), 6),
                "retained_center_after": [float(v) for v in self._retained_center],
                "valid_rows": len(valid_rows),
                "verification_pass": verification_pass,
                "accepted": bool(commit_active or verification_pass),
                "reason": "verification_resweep_pass" if verification_pass else ("verification_resweep_failed_rollback" if verification_pass is False else ("stage_b_commit" if commit_active else "stage_a_measure_only")),
            }
        )
        if abs(yaw_rad) > 0.0 or abs(pitch_rad) > 0.0:
            self.throat_yaw_estimate_rows.append(
                {
                    "case_time_s": round(float(obs.time_s), 6),
                    "cycle": int(rec.get("cycle", 0)),
                    "raw_yaw_deg": round(float(np.rad2deg(yaw_rad)), 6),
                    "raw_pitch_deg": round(float(np.rad2deg(pitch_rad)), 6),
                    "applied_yaw_deg": round(float(np.rad2deg(applied_yaw)), 6),
                    "applied_pitch_deg": round(float(np.rad2deg(applied_pitch)), 6),
                }
            )
        self._throat_sweep_completed = True
        self._throat_sweep = None
        if commit_active:
            reference = center_by_key
            self._start_throat_sweep(
                obs,
                seat,
                "stage_b_commit_verification_resweep",
                verification=True,
                rollback_center=rollback_center,
                reference_centers=reference,
            )
            return np.array(self._throat_sweep["hold_target"], dtype=float)
        if verification_pass is False:
            self._set_state("ATTEMPT_FINISHED", obs)
            return np.array(obs.stage_qpos[:6], dtype=float)
        if not bool(rec.get("verification", False)) and not commit_active:
            resume = np.array(obs.stage_qpos[:6], dtype=float)
            if self._contact_stage_qpos is not None:
                resume[0] = float(self._contact_stage_qpos[0]) + float(cfg.get("measure_resume_progress_m", 0.026))
            self._throat_resume_target = resume
            self._set_state("THROAT_SWEEP_RESUME_UNLOAD", obs)
            return resume
        self._set_state("AXIAL_INSERT", obs)
        return seat + self._policy_offset()

    def _final_seat_advance_config(self) -> dict[str, Any]:
        cfg = {
            "enabled": True,
            "max_cycles": 3,
            "progress_threshold_m": 0.030,
            "target_progress_m": 0.030,
            "pin_near_seat_response": 0.020,
            "key_near_margin": -0.006,
            "key_hint_min_progress_m": 0.030,
            "grip_settle_s": 0.30,
            "increment_m": 0.0004,
            "max_increments": 4,
            "max_cumulative_m": 0.0016,
            "hard_x_reserve_m": 0.003,
            "hold_s": 0.12,
            "minimum_samples": 5,
            "move_timeout_s": 0.75,
            "verify_timeout_s": 0.35,
            "min_seat_improvement": 0.006,
            "strict_eps": 0.005,
            "no_improve_limit": 2,
        }
        cfg.update(self.config.get("final_seat_advance", {}))
        return cfg

    def _near_seat_capture_config(self) -> dict[str, Any]:
        cfg = {
            "enabled": True,
            "max_cycles": 2,
            "progress_threshold_m": 0.026,
            "deep_invalid_progress_m": 0.028,
            "pin_contact_floor": 0.015,
            "min_basin_fraction": 0.50,
            "preload_m": 0.00020,
            "grip_settle_s": 0.25,
            "hold_s": 0.12,
            "minimum_samples": 5,
            "move_timeout_s": 0.75,
            "verify_s": 0.18,
            "score_margin": 0.02,
            "strict_eps": 0.005,
            "min_seat_improvement": 0.020,
            "translation_scales_m": [0.00025, 0.00050, 0.00100],
            "roll_pitch_scales_deg": [0.25, 0.50, 1.00],
            "yaw_scales_deg": [0.50, 1.00, 2.00],
            "apply_beta": 0.85,
        }
        cfg.update(self.config.get("near_seat_capture", {}))
        return cfg

    def _leadin_recovery_improved(self) -> bool:
        if any(row.get("accepted") for row in self.boundary_center_commit_rows):
            return True
        for row in self.leadin_recovery_rows:
            scores = row.get("scores", {})
            selected = row.get("selected_direction", "baseline")
            detail = scores.get(selected, {}) if isinstance(scores, dict) else {}
            if (
                row.get("commit")
                or float(detail.get("progress_response", 0.0) or 0.0) > 0.0001
                or float(detail.get("centering_response", 0.0) or 0.0) > 0.01
            ):
                return True
        return False

    def _lead_in_recovered_near_seat(self, obs: V40Observation) -> bool:
        cfg = self._final_seat_advance_config()
        if not bool(cfg.get("enabled", True)):
            return False
        if self.controller_name != v40_names.TACTILE_PROBE:
            return False
        if self._final_seat_advance_count >= int(cfg.get("max_cycles", 3)):
            return False
        if self._remaining_episode_time_s(obs) < 1.0:
            return False
        sample = self._safe_sample(obs)
        if sample.get("interlock_valid"):
            return False
        if not self._terminal_regrip_ok(obs):
            return False
        if float(sample.get("force_peak_n", sample.get("delta_force_n", 0.0))) > float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0)):
            return False
        summary = self._terminal_pin_summary(sample)
        pin_max = max(summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right"))
        progress = float(sample.get("estimated_progress_m", 0.0))
        leadin_improved = self._leadin_recovery_improved()
        near_progress = progress >= float(cfg.get("progress_threshold_m", 0.026))
        near_pin = pin_max >= float(cfg.get("pin_near_seat_response", 0.020))
        # The key strip can signal during shallow wrong basins, so it is only a
        # near-seat hint after meaningful contact-referenced progress exists.
        near_key_with_progress = bool(progress >= float(cfg.get("key_hint_min_progress_m", 0.022)) and summary["key_margin"] >= float(cfg.get("key_near_margin", -0.006)))
        source_ok = bool(
            leadin_improved
            or self._near_seat_capture_committed
            or self._near_seat_capture_count > 0
        )
        return bool(source_ok and (near_progress or near_pin or near_key_with_progress))

    def _start_final_seat_advance(self, obs: V40Observation, seat: np.ndarray, source_reason: str) -> None:
        self._final_seat_advance_count += 1
        current = np.array(obs.stage_qpos[:6], dtype=float)
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        self._final_seat_advance = {
            "cycle": self._final_seat_advance_count,
            "start_time_s": round(float(obs.time_s), 6),
            "source_reason": source_reason,
            "seat_target": [float(v) for v in (seat + self._policy_offset())],
            "hold_target": [float(v) for v in current],
            "verify_target": [float(v) for v in current],
            "previous_safe_target": [float(v) for v in current],
            "previous_safe_center": [float(v) for v in self._retained_center],
            "start_center": [float(v) for v in self._retained_center],
            "increment_index": 0,
            "cumulative_achieved_m": 0.0,
            "attempted_cumulative_m": 0.0,
            "no_improve_count": 0,
            "start_sample": sample,
            "previous_min_seat": min(summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")),
            "previous_key_margin": summary["key_margin"],
            "next_action": "continue",
        }
        self._final_seat_samples = []
        self._set_state("FINAL_SEAT_STABILIZE_GRIP", obs)

    def _final_seat_can_continue(self) -> bool:
        rec = self._final_seat_advance or {}
        cfg = self._final_seat_advance_config()
        return bool(
            int(rec.get("increment_index", 0)) < int(cfg.get("max_increments", 4))
            and float(rec.get("cumulative_achieved_m", 0.0)) < float(cfg.get("max_cumulative_m", 0.0016)) - 1e-9
            and int(rec.get("no_improve_count", 0)) < int(cfg.get("no_improve_limit", 2))
        )

    def _prepare_final_seat_increment(self, obs: V40Observation) -> None:
        rec = self._final_seat_advance
        cfg = self._final_seat_advance_config()
        before = self._safe_sample(obs)
        current = np.array(obs.stage_qpos[:6], dtype=float)
        increment = float(cfg.get("increment_m", 0.0004))
        hard_reserve = float(cfg.get("hard_x_reserve_m", 0.003))
        start_center = np.array(rec.get("start_center", self._retained_center), dtype=float)
        attempted = float(rec.get("attempted_cumulative_m", 0.0)) + increment
        allowed = min(float(cfg.get("max_cumulative_m", 0.0016)), hard_reserve)
        load = current.copy()
        load[0] += max(0.0, min(increment, allowed - float(rec.get("attempted_cumulative_m", 0.0))))
        rec.update(
            {
                "increment_index": int(rec.get("increment_index", 0)) + 1,
                "step_start_qpos": [float(v) for v in current],
                "load_target": [float(v) for v in load],
                "verify_target": [float(v) for v in load],
                "before_sample": before,
                "before_center": [float(v) for v in self._retained_center],
                "rollback_target": [float(v) for v in current],
                "rollback_center": [float(v) for v in self._retained_center],
                "requested_increment_m": float(load[0] - current[0]),
                "attempted_cumulative_m": min(attempted, allowed),
                "start_center": [float(v) for v in start_center],
            }
        )
        self._final_seat_samples = []

    def _finish_final_seat_increment(self, obs: V40Observation) -> None:
        rec = self._final_seat_advance
        cfg = self._final_seat_advance_config()
        before = rec.get("before_sample", {})
        after = self._safe_sample(obs)
        before_summary = self._terminal_pin_summary(before)
        after_summary = self._terminal_pin_summary(after)
        min_before = min(before_summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right"))
        min_after = min(after_summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right"))
        step_start = np.array(rec.get("step_start_qpos", obs.stage_qpos[:6]), dtype=float)
        achieved = float(obs.stage_qpos[0]) - float(step_start[0])
        cumulative = max(0.0, float(rec.get("cumulative_achieved_m", 0.0)) + max(0.0, achieved))
        samples = list(self._final_seat_samples)
        force_peak = max([float(sample.get("force_peak_n", 0.0)) for sample in samples] + [float(after.get("force_peak_n", 0.0))])
        force_safe = force_peak <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        grip_valid = bool(all(sample.get("grip_valid", False) for sample in samples) and self._terminal_regrip_ok(obs))
        eps = float(cfg.get("strict_eps", 0.005))
        min_improvement = float(cfg.get("min_seat_improvement", 0.006))
        seat_regressed = min_after < min_before - eps
        interlock_valid = bool(after.get("interlock_valid"))
        if seat_regressed and not interlock_valid:
            self._near_seat_final_x_regressed = True
        seat_improved = min_after >= min_before + min_improvement
        key_improved = after_summary["key_margin"] >= before_summary["key_margin"] + eps
        key_preserved = after_summary["key_margin"] >= before_summary["key_margin"] - eps
        progress_improved = float(after.get("estimated_progress_m", 0.0)) >= float(before.get("estimated_progress_m", 0.0)) + float(cfg.get("min_progress_improvement_m", 0.00010))
        accepted = bool(force_safe and grip_valid and (interlock_valid or (seat_improved and key_preserved) or (progress_improved and not seat_regressed) or (key_improved and not seat_regressed)))
        if seat_regressed and not interlock_valid:
            accepted = False
        hard_reserve = float(cfg.get("hard_x_reserve_m", 0.003))
        max_cumulative = min(float(cfg.get("max_cumulative_m", 0.0016)), hard_reserve)
        if accepted:
            start_center = np.array(rec.get("start_center", self._retained_center), dtype=float)
            self._retained_center = np.array(self._retained_center, dtype=float)
            self._retained_center[0] = float(np.clip(start_center[0] + cumulative, 0.0, hard_reserve))
            rec["previous_safe_center"] = [float(v) for v in self._retained_center]
            rec["previous_safe_target"] = [float(v) for v in obs.stage_qpos[:6]]
            rec["previous_min_seat"] = min_after
            rec["previous_key_margin"] = after_summary["key_margin"]
            rec["cumulative_achieved_m"] = cumulative
            rec["no_improve_count"] = 0 if (seat_improved or key_improved or progress_improved or interlock_valid) else int(rec.get("no_improve_count", 0)) + 1
        else:
            rec["no_improve_count"] = int(rec.get("no_improve_count", 0)) + 1
            self._retained_center = np.array(rec.get("rollback_center", self._retained_center), dtype=float)
        action = "exit"
        if interlock_valid and force_safe and grip_valid:
            action = "verify"
        elif not accepted and achieved > 0.00005:
            action = "rollback"
        elif accepted and self._final_seat_can_continue() and cumulative < max_cumulative - 1e-9:
            action = "continue"
        elif accepted:
            action = "verify"
        elif int(rec.get("no_improve_count", 0)) < int(cfg.get("no_improve_limit", 2)) and force_safe and grip_valid and cumulative < max_cumulative - 1e-9:
            action = "continue"
        row = {
            "simulation_time_s": round(float(obs.time_s), 6),
            "cycle": int(rec.get("cycle", 0)),
            "increment_index": int(rec.get("increment_index", 0)),
            "source_reason": rec.get("source_reason"),
            "requested_x_increment_m": float(rec.get("requested_increment_m", 0.0)),
            "achieved_x_increment_m": achieved,
            "cumulative_achieved_x_m": cumulative,
            "estimated_progress_before": float(before.get("estimated_progress_m", 0.0)),
            "estimated_progress_after": float(after.get("estimated_progress_m", 0.0)),
            "min_seat_before": min_before,
            "min_seat_after": min_after,
            "key_before": before_summary["key_margin"],
            "key_after": after_summary["key_margin"],
            "interlock_valid": interlock_valid,
            "force_peak": force_peak,
            "force_safe": force_safe,
            "grip_valid": grip_valid,
            "seat_regressed": seat_regressed,
            "seat_improved": seat_improved,
            "key_improved": key_improved,
            "progress_improved": progress_improved,
            "accepted": accepted,
            "action": action,
            "reason": (
                "combined_interlock_valid"
                if interlock_valid
                else "seat_compression_improved"
                if accepted and seat_improved
                else "contact_progress_improved"
                if accepted and progress_improved
                else "key_improved_without_seat_regression"
                if accepted and key_improved
                else "seat_regression_rejected"
                if seat_regressed
                else "force_or_grip_unsafe"
                if not (force_safe and grip_valid)
                else "no_final_seat_progress"
            ),
        }
        rec["next_action"] = action
        rec["last_row"] = row
        self.final_seat_advance_rows.append(row)

    def _finish_final_seat_rollback(self, obs: V40Observation) -> None:
        rec = self._final_seat_advance or {}
        row = rec.get("last_row", {})
        rollback = self._safe_sample(obs)
        rollback_summary = self._terminal_pin_summary(rollback)
        self._retained_center = np.array(rec.get("rollback_center", self._retained_center), dtype=float)
        row["rollback_triggered"] = True
        row["rollback_actual_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
        row["min_seat_after_rollback"] = min(rollback_summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right"))
        row["key_after_rollback"] = rollback_summary["key_margin"]
        row["rollback_status"] = "PASS"

    def _terminal_recovery_available(self) -> bool:
        cfg = self._terminal_recovery_config()
        return bool(
            cfg.get("enabled", True)
            and self.controller_name == v40_names.TACTILE_PROBE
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

    def _near_seat_pin_vector(self, sample_or_aggregate: dict[str, Any]) -> dict[str, Any]:
        pins = sample_or_aggregate.get("seat_pin_compression_median") or sample_or_aggregate.get("seat_pin_compression", {})
        ul = float(pins.get("upper_left", 0.0))
        ur = float(pins.get("upper_right", 0.0))
        ll = float(pins.get("lower_left", 0.0))
        lr = float(pins.get("lower_right", 0.0))
        values = [ul, ur, ll, lr]
        left_avg = 0.5 * (ul + ll)
        right_avg = 0.5 * (ur + lr)
        upper_avg = 0.5 * (ul + ur)
        lower_avg = 0.5 * (ll + lr)

        def scalar(key: str, field: str = "median", default: float = 0.0) -> float:
            value = sample_or_aggregate.get(key, default)
            if isinstance(value, dict):
                return float(value.get(field, value.get("median", default)))
            return float(value)

        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        key_threshold = float(self.config.get("contact_cloud_pins", {}).get("min_key_compression", 0.0))
        key_signal = scalar("key_interlock_margin")
        return {
            "pins": {"upper_left": ul, "upper_right": ur, "lower_left": ll, "lower_right": lr},
            "min_seat": min(values),
            "min_seat_margin": min(values) - threshold,
            "pins_above_half": sum(1 for value in values if value >= 0.5 * threshold),
            "spread": max(values) - min(values),
            "left_right_imbalance": abs(left_avg - right_avg),
            "upper_lower_imbalance": abs(upper_avg - lower_avg),
            "diagonal_imbalance": abs((ul + lr) - (ur + ll)),
            "key_signal": key_signal,
            "key_margin": key_signal - key_threshold,
            "force": scalar("force_peak_n", "max"),
            "grip_fraction": float(sample_or_aggregate.get("grip_valid_fraction", 1.0 if sample_or_aggregate.get("grip_valid") else 0.0)),
            "progress": scalar("estimated_progress_m"),
            "interlock_valid_fraction": float(sample_or_aggregate.get("interlock_valid_fraction", 1.0 if sample_or_aggregate.get("interlock_valid") else 0.0)),
        }

    def near_seat_pin_basin_score(self, sample_or_aggregate: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, Any]:
        vector = self._near_seat_pin_vector(sample_or_aggregate)
        base = self._near_seat_pin_vector(baseline or {})
        force_limit = float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        score = (
            5.0 * vector["min_seat"]
            + 0.6 * vector["pins_above_half"]
            + 2.0 * max(0.0, vector["key_margin"])
            + 6.0 * (vector["min_seat"] - base["min_seat"])
            + 1.0 * (vector["key_margin"] - base["key_margin"])
            + 0.5 * vector["grip_fraction"]
            - 2.5 * vector["spread"]
            - 2.0 * vector["left_right_imbalance"]
            - 2.0 * vector["upper_lower_imbalance"]
            - 1.5 * vector["diagonal_imbalance"]
            - 0.04 * max(0.0, vector["force"] - force_limit)
        )
        return {**vector, "score": float(score)}

    def _near_seat_pin_basin_good(self, sample: dict[str, Any]) -> bool:
        vector = self._near_seat_pin_vector(sample)
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        return bool(vector["min_seat"] >= float(self._near_seat_capture_config().get("min_basin_fraction", 0.5)) * threshold and vector["key_margin"] >= -0.02)

    def _near_seat_pose_capture_needed(self, obs: V40Observation) -> bool:
        cfg = self._near_seat_capture_config()
        if not bool(cfg.get("enabled", True)):
            return False
        if self.controller_name != v40_names.TACTILE_PROBE:
            return False
        if self._near_seat_capture_count >= int(cfg.get("max_cycles", 6)):
            return False
        if self._remaining_episode_time_s(obs) < 1.25:
            return False
        sample = self._safe_sample(obs)
        if sample.get("interlock_valid"):
            return False
        if not self._terminal_regrip_ok(obs):
            return False
        if float(sample.get("force_peak_n", 0.0)) > float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0)):
            return False
        progress = float(sample.get("estimated_progress_m", 0.0))
        seat_target = self._target_stage("bridge_nominal_seat_stage") + self._policy_offset()
        deep_invalid_source = bool(
            progress >= float(cfg.get("deep_invalid_progress_m", 0.028))
            and self._near_seat_target(obs, seat_target)
        )
        source_ok = bool(
            self._leadin_recovery_improved()
            or self._terminal_interlock_recovery_count > 0
            or self._near_seat_capture_count > 0
            or self._near_seat_final_x_regressed
            or deep_invalid_source
        )
        if not source_ok:
            return False
        if progress < float(cfg.get("progress_threshold_m", 0.026)):
            return False
        summary = self._terminal_pin_summary(sample)
        pins = [summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")]
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        has_pin_or_key_signal = bool(max(pins) >= float(cfg.get("pin_contact_floor", 0.015)) or summary["key_margin"] >= -0.02)
        weak_basin = bool(0.0 < min(pins) < threshold or max(pins) >= float(cfg.get("pin_contact_floor", 0.015)))
        return bool(has_pin_or_key_signal and (weak_basin or self._near_seat_final_x_regressed))

    def _near_seat_axis_from_residuals(self, obs: V40Observation) -> tuple[str, float, str, dict[str, float]]:
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        missing_left = max(summary["missing_upper_left"], 0.0) + max(summary["missing_lower_left"], 0.0)
        missing_right = max(summary["missing_upper_right"], 0.0) + max(summary["missing_lower_right"], 0.0)
        missing_upper = max(summary["missing_upper_left"], 0.0) + max(summary["missing_upper_right"], 0.0)
        missing_lower = max(summary["missing_lower_left"], 0.0) + max(summary["missing_lower_right"], 0.0)
        residuals = {
            "Y": 4.0 * abs(summary["left_right_diff"]) + 0.5 * abs(missing_left - missing_right),
            "Z": 4.0 * abs(summary["upper_lower_diff"]) + 0.5 * abs(missing_upper - missing_lower),
            "roll": 6.0 * abs(summary["diagonal_imbalance"]) + 0.5 * max(-summary["key_margin"], 0.0),
            "pitch": 1.5 * abs(summary["upper_lower_diff"]),
            "yaw": 1.5 * abs(summary["left_right_diff"]) + 0.75 * max(-summary["key_margin"], 0.0),
        }
        if sample.get("four_seat_valid") and not sample.get("key_valid"):
            residuals["roll"] += 0.5
            residuals["yaw"] += 0.5
            reason = "four_seat_present_key_margin_missing"
        else:
            reason = "largest_pin_basin_residual"
        axis = max(residuals.items(), key=lambda item: item[1])[0]
        cfg = self._near_seat_capture_config()
        attempts = int(self._near_seat_axis_attempts.get(axis, 0))
        if axis in {"Y", "Z"}:
            scales = [float(v) for v in cfg.get("translation_scales_m", [0.00025, 0.0005, 0.001])]
        elif axis == "yaw":
            scales = [float(v) for v in cfg.get("yaw_scales_deg", [0.5, 1.0, 2.0])]
        else:
            scales = [float(v) for v in cfg.get("roll_pitch_scales_deg", [0.25, 0.5, 1.0])]
        scale = scales[min(attempts, len(scales) - 1)]
        row = {
            "time_s": round(float(obs.time_s), 6),
            "pin_values": {key: round(float(summary[key]), 8) for key in ("upper_left", "upper_right", "lower_left", "lower_right")},
            "key_value": round(float(summary["key_margin"]), 8),
            "residual_vector": {key: round(float(value), 8) for key, value in residuals.items()},
            "selected_axis": axis,
            "selected_scale": scale,
            "reason": reason,
        }
        self.pin_residual_rows.append(row)
        return axis, scale, reason, residuals

    def _start_near_seat_pose_capture(self, obs: V40Observation, source_reason: str) -> None:
        self._near_seat_capture_count += 1
        cfg = self._near_seat_capture_config()
        current = np.array(obs.stage_qpos[:6], dtype=float)
        preload = current.copy()
        preload[0] += float(cfg.get("preload_m", 0.0002))
        axis, scale, reason, residuals = self._near_seat_axis_from_residuals(obs)
        self._near_seat_axis_attempts[axis] = int(self._near_seat_axis_attempts.get(axis, 0)) + 1
        self._near_seat_capture = {
            "cycle": self._near_seat_capture_count,
            "source_reason": source_reason,
            "axis": axis,
            "scale": scale,
            "axis_reason": reason,
            "residuals": residuals,
            "start_center": [float(v) for v in self._retained_center],
            "retained_center_before": [float(v) for v in self._retained_center],
            "preload_target": [float(v) for v in preload],
            "baseline_target": [float(v) for v in preload],
            "candidates": {},
            "start_sample": self._safe_sample(obs),
        }
        self._near_seat_capture_samples = []
        self._set_state("NEAR_SEAT_CAPTURE_PRELOAD", obs)

    def _prepare_near_seat_capture_triplet(self, obs: V40Observation) -> None:
        rec = self._near_seat_capture
        baseline = np.array(rec.get("preload_target", obs.stage_qpos[:6]), dtype=float)
        delta = stage_delta(str(rec["axis"]), float(rec["scale"]))
        rec["baseline_target"] = [float(v) for v in baseline]
        rec["negative_target"] = [float(v) for v in baseline - delta]
        rec["positive_target"] = [float(v) for v in baseline + delta]
        for name in ("baseline", "negative", "positive"):
            rec.setdefault("candidates", {})[name] = {"samples": [], "target": rec[f"{name}_target"]}

    def _near_seat_capture_candidate_step(self, obs: V40Observation, name: str, next_state: str) -> tuple[np.ndarray, str]:
        rec = self._near_seat_capture
        cfg = self._near_seat_capture_config()
        candidate = rec.setdefault("candidates", {}).setdefault(name, {"samples": []})
        target = np.array(candidate.get("target", rec.get(f"{name}_target", obs.stage_qpos[:6])), dtype=float)
        phase = candidate.get("phase", "move")
        if phase == "move":
            if self._stage_converged(obs, target, tol=0.0010) or obs.time_s - self._state_enter_time >= float(cfg.get("move_timeout_s", 0.75)):
                candidate["reached_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "hold"
                candidate["phase_time_s"] = float(obs.time_s)
                self._near_seat_capture_samples = []
            return target, f"near_seat_capture_{name}_move"
        self._near_seat_capture_samples.append(self._safe_sample(obs))
        if float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= float(cfg.get("hold_s", 0.12)) and len(self._near_seat_capture_samples) >= int(cfg.get("minimum_samples", 5)):
            candidate["samples"] = list(self._near_seat_capture_samples)
            candidate["aggregate"] = robust_aggregate(self._near_seat_capture_samples)
            candidate["hold_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
            self._set_state(next_state, obs)
        return target, f"near_seat_capture_{name}_hold"

    def _finish_near_seat_capture_triplet(self, obs: V40Observation) -> None:
        rec = self._near_seat_capture
        cfg = self._near_seat_capture_config()
        baseline = rec["candidates"].get("baseline", {}).get("aggregate", {})
        baseline_score = self.near_seat_pin_basin_score(baseline, baseline)
        scores: dict[str, dict[str, Any]] = {"baseline": baseline_score}
        eligible: dict[str, bool] = {"baseline": True}
        eps = float(cfg.get("strict_eps", 0.005))
        min_improvement = float(cfg.get("min_seat_improvement", 0.020))
        force_limit = float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        selected = "baseline"
        for name in ("negative", "positive"):
            aggregate = rec["candidates"].get(name, {}).get("aggregate", {})
            detail = self.near_seat_pin_basin_score(aggregate, baseline)
            scores[name] = detail
            min_not_worse = detail["min_seat"] >= baseline_score["min_seat"] - eps
            key_ok = not (baseline_score["key_margin"] >= 0.0 and detail["key_margin"] < 0.0)
            force_ok = detail["force"] <= force_limit
            grip_ok = detail["grip_fraction"] > 0.8
            improves_min = detail["min_seat"] >= baseline_score["min_seat"] + min_improvement
            improves_score = detail["score"] >= baseline_score["score"] + float(cfg.get("score_margin", 0.02))
            eligible[name] = bool(min_not_worse and key_ok and force_ok and grip_ok and (improves_min or improves_score))
        choices = [name for name in ("negative", "positive") if eligible.get(name)]
        if choices:
            selected = max(choices, key=lambda name: (scores[name]["min_seat"] - baseline_score["min_seat"], scores[name]["score"]))
        old_center = np.array(self._retained_center, dtype=float)
        proposed = old_center.copy()
        if selected != "baseline":
            sign = -1.0 if selected == "negative" else 1.0
            proposed = self._clamp_center(old_center + float(cfg.get("apply_beta", 0.85)) * sign * stage_delta(str(rec["axis"]), float(rec["scale"])))
        row = {
            "simulation_time_s": round(float(obs.time_s), 6),
            "cycle": int(rec["cycle"]),
            "axis": rec.get("axis"),
            "scale": rec.get("scale"),
            "source_reason": rec.get("source_reason"),
            "axis_reason": rec.get("axis_reason"),
            "baseline_target": rec.get("baseline_target"),
            "negative_target": rec.get("negative_target"),
            "positive_target": rec.get("positive_target"),
            "identical_light_x_preload": True,
            "scores": {name: {key: (round(float(value), 8) if isinstance(value, (int, float)) else value) for key, value in detail.items() if key != "pins"} for name, detail in scores.items()},
            "candidate_eligible": eligible,
            "selected_direction": selected,
            "commit": selected != "baseline",
            "rollback": selected == "baseline",
            "proposed_center": [float(v) for v in proposed],
            "retained_center_before": [float(v) for v in old_center],
            "retained_center_after": [float(v) for v in (proposed if selected != "baseline" else old_center)],
            "min_seat_improvement": round(float(scores[selected]["min_seat"] - baseline_score["min_seat"]), 8),
            "key_margin_change": round(float(scores[selected]["key_margin"] - baseline_score["key_margin"]), 8),
            "rejected_reason": None if selected != "baseline" else "no_candidate_improved_pin_basin",
        }
        rec["decision"] = row
        rec["selected_direction"] = selected
        rec["proposed_center"] = [float(v) for v in proposed]
        self.near_seat_capture_rows.append(row)
        self.near_seat_candidate_acceptance_rows.append(row)

    def _near_seat_capture_apply_target(self, obs: V40Observation) -> np.ndarray:
        rec = self._near_seat_capture
        selected = rec.get("selected_direction", "baseline")
        if selected == "baseline":
            rec["verify_target"] = rec.get("baseline_target", [float(v) for v in obs.stage_qpos[:6]])
            self._seat_persistence_s = 0.0
            self._set_state("NEAR_SEAT_CAPTURE_VERIFY", obs)
            return np.array(rec["verify_target"], dtype=float)
        target = np.array(rec["candidates"][selected].get("target", rec.get(f"{selected}_target", obs.stage_qpos[:6])), dtype=float)
        if self._stage_converged(obs, target, tol=0.0010) or obs.time_s - self._state_enter_time >= float(self._near_seat_capture_config().get("move_timeout_s", 0.75)):
            if not rec.get("center_committed"):
                self._retained_center = np.array(rec["proposed_center"], dtype=float)
                self._last_correction_tick = self._control_tick
                self._near_seat_capture_committed = True
                rec["center_committed"] = True
            rec["verify_target"] = [float(v) for v in target]
            self._seat_persistence_s = 0.0
            self._set_state("NEAR_SEAT_CAPTURE_VERIFY", obs)
        return target

    def _near_seat_capture_can_start_final(self, obs: V40Observation) -> bool:
        sample = self._safe_sample(obs)
        cfg = self._near_seat_capture_config()
        force_limit = float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        progress = float(sample.get("estimated_progress_m", 0.0))
        force_safe = float(sample.get("force_peak_n", sample.get("delta_force_n", 0.0))) <= force_limit
        if sample.get("interlock_valid") or not force_safe or not self._terminal_regrip_ok(obs):
            return False
        if self._near_seat_capture_committed:
            return True
        last = (self.near_seat_capture_rows[-1] if self.near_seat_capture_rows else {})
        no_seat_regression = float(last.get("min_seat_improvement", 0.0) or 0.0) >= -float(cfg.get("strict_eps", 0.005))
        has_pin_contact = max(self._terminal_pin_summary(sample)[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")) >= float(cfg.get("pin_contact_floor", 0.015))
        near_progress = progress >= float(cfg.get("progress_threshold_m", 0.026))
        return bool((has_pin_contact and no_seat_regression) or near_progress)

    def _terminal_all_pins_low(self, summary: dict[str, float]) -> bool:
        cfg = self._terminal_recovery_config()
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        low_fraction = float(cfg.get("all_low_fraction", 0.5))
        low_cutoff = threshold * low_fraction
        pins = [summary["upper_left"], summary["upper_right"], summary["lower_left"], summary["lower_right"]]
        if threshold > 0.0 and all(value < low_cutoff for value in pins):
            return True
        spread = max(pins) - min(pins)
        side_dominance = max(abs(summary["left_right_diff"]), abs(summary["upper_lower_diff"]))
        strong_margin = float(cfg.get("strong_negative_margin_fraction", 0.05)) * max(threshold, 1e-6)
        low_spread = float(cfg.get("low_spread_fraction", 0.12)) * max(threshold, 1e-6)
        low_side_dominance = float(cfg.get("low_side_dominance_fraction", 0.10)) * max(threshold, 1e-6)
        return bool(
            summary["min_seat_margin"] < -strong_margin
            and spread < low_spread
            and side_dominance < low_side_dominance
        )

    def _remaining_episode_time_s(self, obs: V40Observation) -> float:
        return float(self.config.get("simulation", {}).get("max_time_s", 34.0)) - float(obs.time_s)

    def _can_start_full_terminal_recovery(self, obs: V40Observation) -> bool:
        cfg = self._terminal_recovery_config()
        return self._remaining_episode_time_s(obs) >= float(cfg.get("minimum_remaining_time_s", 4.0))

    def _can_start_terminal_recovery_now(self, obs: V40Observation) -> bool:
        if self._can_start_full_terminal_recovery(obs):
            return True
        max_x_reseats = int(self._terminal_recovery_config().get("max_x_reseat_cycles", 2))
        summary = self._terminal_pin_summary(self._safe_sample(obs))
        return bool(self._terminal_all_pins_low(summary) and self._terminal_x_reseat_count < max_x_reseats)

    def _leadin_recovery_available(self, obs: V40Observation) -> bool:
        cfg = self._leadin_recovery_config()
        return bool(
            cfg.get("enabled", True)
            and self.controller_name == v40_names.TACTILE_PROBE
            and self._leadin_recovery_count < int(cfg.get("max_cycles", 4))
            and self._remaining_episode_time_s(obs) >= float(cfg.get("minimum_remaining_time_s", 3.0))
        )

    def _leadin_progress_stalled(self, obs: V40Observation, progress: float) -> bool:
        now = float(obs.time_s)
        if not self._leadin_progress_history or abs(self._leadin_progress_history[-1][0] - now) > 1e-9:
            self._leadin_progress_history.append((now, float(progress)))
        window_s = float(self._leadin_recovery_config().get("stall_window_s", 0.18))
        self._leadin_progress_history = [(t, p) for t, p in self._leadin_progress_history if now - t <= max(window_s, 0.02)]
        if len(self._leadin_progress_history) < 4:
            return False
        values = [p for _, p in self._leadin_progress_history]
        return bool(max(values) - min(values) <= float(self._leadin_recovery_config().get("stall_progress_m", 0.00025)))

    def _shallow_leadin_jam_detected(self, obs: V40Observation) -> bool:
        if not self._leadin_recovery_available(obs) or self._contact_stage_qpos is None:
            return False
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        progress = float(sample.get("estimated_progress_m", 0.0))
        if self._leadin_recovery_count > 0 and not self._leadin_recovery_improved() and progress >= 0.018:
            return False
        if progress >= float(self._leadin_recovery_config().get("max_progress_m", 0.018)):
            return False
        if sample.get("interlock_valid"):
            return False
        all_low = self._terminal_all_pins_low(summary) or max(
            summary["upper_left"], summary["upper_right"], summary["lower_left"], summary["lower_right"]
        ) < 0.08
        if not all_low:
            return False
        seat_target = self._target_stage("bridge_nominal_seat_stage") + self._policy_offset()
        advancing = float(seat_target[0]) > float(obs.stage_qpos[0]) + 0.0004
        contact_load = bool(
            float(sample.get("nose_total_n", 0.0)) > float(self.config.get("contact", {}).get("nose_noise_n", 0.003))
            or float(sample.get("delta_force_n", 0.0)) > 0.05
            or float(sample.get("delta_torque_nm", 0.0)) > 0.006
            or float(sample.get("delta_compliance_yz_m", 0.0)) > 0.00004
            or float(summary.get("key_margin", -1.0)) >= 0.0
        )
        return bool(advancing and contact_load and self._leadin_progress_stalled(obs, progress))

    def _probe_leadin_recovery_ready(self, obs: V40Observation) -> bool:
        if not self._leadin_recovery_available(obs) or self._contact_stage_qpos is None:
            return False
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        progress = float(sample.get("estimated_progress_m", 0.0))
        if self._leadin_recovery_count > 0 and not self._leadin_recovery_improved() and progress >= 0.018:
            return False
        if progress >= float(self._leadin_recovery_config().get("max_progress_m", 0.018)):
            return False
        if sample.get("interlock_valid"):
            return False
        all_low = self._terminal_all_pins_low(summary) or max(
            summary["upper_left"], summary["upper_right"], summary["lower_left"], summary["lower_right"]
        ) < 0.08
        contact_load = bool(
            float(sample.get("nose_total_n", 0.0)) > float(self.config.get("contact", {}).get("nose_noise_n", 0.003))
            or float(sample.get("delta_force_n", 0.0)) > 0.05
            or float(sample.get("delta_torque_nm", 0.0)) > 0.006
            or float(sample.get("delta_compliance_yz_m", 0.0)) > 0.00004
            or float(summary.get("key_margin", -1.0)) >= 0.0
        )
        return bool(all_low and contact_load)

    def _near_depth_grip_stabilization_ready(self, obs: V40Observation) -> bool:
        if self.controller_name != v40_names.TACTILE_PROBE or self._terminal_grip_stabilized_this_episode:
            return False
        if self._grip_ok(obs):
            return False
        sample = self._safe_sample(obs)
        if sample.get("interlock_valid"):
            return False
        if float(sample.get("estimated_progress_m", 0.0)) < 0.028:
            return False
        if self._remaining_episode_time_s(obs) < 1.0:
            return False
        summary = self._terminal_pin_summary(sample)
        near_or_keyed = bool(
            max(summary["upper_left"], summary["upper_right"], summary["lower_left"], summary["lower_right"]) > 0.08
            or float(summary.get("key_margin", -1.0)) >= -0.005
        )
        return bool(near_or_keyed)

    def _near_seat_target(self, obs: V40Observation, target: np.ndarray) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        err = qpos - np.array(target, dtype=float)
        return bool(
            abs(float(err[0])) <= 0.0015
            and np.max(np.abs(err[1:3])) <= 0.004
            and np.max(np.abs(err[3:])) <= np.deg2rad(4.0)
            and np.max(np.abs(qvel)) <= 0.018
        )

    def _probe_axis_repeat_count(self) -> int:
        if not self.probe_triplets:
            return 0
        last_axis = self.probe_triplets[-1].get("axis")
        count = 0
        for row in reversed(self.probe_triplets):
            if row.get("axis") != last_axis:
                break
            count += 1
        return count

    def _probe_terminal_recovery_ready(self, obs: V40Observation, seat: np.ndarray) -> bool:
        if self.controller_name != v40_names.TACTILE_PROBE or not self._terminal_recovery_available():
            return False
        if not self._can_start_terminal_recovery_now(obs):
            return False
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        near_contact = bool(
            float(sample.get("estimated_progress_m", 0.0)) >= 0.010
            or float(sample.get("nose_total_n", 0.0)) > 0.01
            or float(summary.get("key_margin", -1.0)) >= 0.0
            or max(summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")) > 0.02
        )
        if not near_contact:
            return False
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        near_seat_invalid = self._near_seat_target(obs, seat + self._policy_offset()) and not bool(sample.get("interlock_valid"))
        return bool(
            self._remaining_episode_time_s(obs) < 8.0
            or self._probe_index >= max_triplets
            or (self._probe_axis_repeat_count() > 2 and self._consecutive_no_improve_probes > 0)
            or self._terminal_all_pins_low(summary)
            or near_seat_invalid
        )

    def _early_interlock_recovery_ready(self, obs: V40Observation, target: np.ndarray) -> bool:
        if self.controller_name != v40_names.TACTILE_PROBE or not self._terminal_recovery_available():
            self._near_seat_interlock_invalid_s = 0.0
            return False
        if not self._near_seat_target(obs, target):
            self._near_seat_interlock_invalid_s = 0.0
            return False
        sample = self._safe_sample(obs)
        if float(sample.get("estimated_progress_m", 0.0)) < 0.028:
            self._near_seat_interlock_invalid_s = 0.0
            return False
        if sample.get("interlock_valid"):
            self._near_seat_interlock_invalid_s = 0.0
            return False
        self._near_seat_interlock_invalid_s += float(self.config["simulation"]["control_dt_s"])
        return bool(
            self._near_seat_interlock_invalid_s >= float(self._terminal_recovery_config().get("early_invalid_s", 0.2))
            and self._can_start_terminal_recovery_now(obs)
        )

    def _terminal_axis_from_residuals(self, obs: V40Observation) -> tuple[str, str, dict[str, float]]:
        sample = self._safe_sample(obs)
        summary = self._terminal_pin_summary(sample)
        missing_left = max(summary["missing_upper_left"], 0.0) + max(summary["missing_lower_left"], 0.0)
        missing_right = max(summary["missing_upper_right"], 0.0) + max(summary["missing_lower_right"], 0.0)
        missing_upper = max(summary["missing_upper_left"], 0.0) + max(summary["missing_upper_right"], 0.0)
        missing_lower = max(summary["missing_lower_left"], 0.0) + max(summary["missing_lower_right"], 0.0)
        all_low = self._terminal_all_pins_low(summary)
        diagonal_missing = (
            summary["missing_upper_left"] > 0.0 and summary["missing_lower_right"] > 0.0
        ) or (
            summary["missing_upper_right"] > 0.0 and summary["missing_lower_left"] > 0.0
        )
        depth_short = summary["min_seat_margin"] < 0.0
        scores = {
            "Y": abs(missing_left - missing_right) + abs(summary["left_right_diff"]),
            "Z": abs(missing_upper - missing_lower) + abs(summary["upper_lower_diff"]),
            "roll": abs(summary["diagonal_imbalance"]) + max(-summary["key_margin"], 0.0),
            "pitch": abs(summary["upper_lower_diff"]) + 0.5 * max(-summary["min_seat_margin"], 0.0),
            "yaw": abs(summary["left_right_diff"]) + 0.75 * max(-summary["key_margin"], 0.0),
        }
        reason = "largest_normalized_interlock_residual"
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        min_seat_compression = min(summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right"))
        near_seated = min_seat_compression >= float(self._terminal_recovery_config().get("x_depth_spatial_probe_fraction", 0.8)) * threshold
        if all_low:
            reason = "all_four_seat_pins_low_prioritize_x_reseat"
        elif depth_short and not near_seated:
            reason = "negative_seat_depth_margin_prioritize_progressive_x_advance"
        elif depth_short and near_seated:
            reason = "near_threshold_depth_short_use_spatial_interlock_residual"
        elif sample.get("four_seat_valid") and not sample.get("key_valid"):
            scores["roll"] += 1.0
            scores["yaw"] += 0.75
            reason = "four_seat_valid_key_missing_prioritize_roll_yaw"
        elif diagonal_missing:
            scores["roll"] += 0.75
            reason = "diagonal_missing_pins_prioritize_roll"
        selected = max(scores.items(), key=lambda item: item[1])[0]
        if all_low or (depth_short and not near_seated):
            selected = "X_RESEAT"
        self.axis_decision_rows.append(
            {
                "time_s": round(float(obs.time_s), 6),
                "residual_vector": {key: round(float(value), 8) for key, value in scores.items()},
                "selected_axis": selected,
                "selected_scale": float(self._terminal_recovery_config().get("progressive_x_increment_m", 0.0006)) if selected == "X_RESEAT" else None,
                "reason": reason,
                "pin_margins": {key: round(float(value), 8) for key, value in summary.items() if key.startswith("missing_") or key.endswith("_margin")},
                "key_margin": round(float(summary["key_margin"]), 8),
                "previous_correction_center": [float(v) for v in getattr(self, "_retained_center", np.zeros(6, dtype=float))],
            }
        )
        return selected, reason, summary

    def _leadin_axis_from_residuals(self, obs: V40Observation) -> tuple[str, float, str, dict[str, float]]:
        sample = self._safe_sample(obs)
        nose = sample.get("nose_touch", {})
        residuals = {
            "Y": abs(float(sample.get("signed_lr_touch_n", 0.0))) + 0.35 * abs(float(sample.get("delta_torque_z_nm", 0.0))) + 60.0 * abs(float(sample.get("delta_compliance_y_m", 0.0))),
            "Z": abs(float(sample.get("signed_tb_touch_n", 0.0))) + 0.35 * abs(float(sample.get("delta_torque_y_nm", 0.0))) + 60.0 * abs(float(sample.get("delta_compliance_z_m", 0.0))),
            "yaw": abs(float(sample.get("signed_lr_touch_n", 0.0))) + 0.25 * abs(float(sample.get("delta_torque_z_nm", 0.0))) + 0.10 * float(nose.get("key", 0.0)),
            "roll": 0.4 * abs(float(sample.get("delta_torque_x_nm", 0.0))) + 0.25 * float(nose.get("key", 0.0)),
        }
        ordered = sorted(residuals.items(), key=lambda item: item[1], reverse=True)
        axis = ordered[0][0] if ordered else "Y"
        if axis == "roll" and residuals["roll"] < max(residuals["Y"], residuals["Z"], residuals["yaw"], 1e-9) * 1.15:
            axis = max(("Y", "Z", "yaw"), key=lambda key: residuals[key])
        attempts = int(self._leadin_axis_attempts.get(axis, 0))
        cfg = self._leadin_recovery_config()
        if axis in {"Y", "Z"}:
            scales = [float(v) for v in cfg.get("translation_scales_m", [0.001, 0.002, 0.0035])]
        elif axis == "yaw":
            scales = [float(v) for v in cfg.get("yaw_scales_deg", [1.0, 2.0, 4.0])]
        else:
            scales = [float(v) for v in cfg.get("roll_scales_deg", [1.0, 2.0])]
        scale = scales[min(attempts, len(scales) - 1)]
        reason = "shallow_leadin_progress_stall_residual_priority"
        row = {
            "time_s": round(float(obs.time_s), 6),
            "residual_vector": {key: round(float(value), 8) for key, value in residuals.items()},
            "selected_axis": axis,
            "selected_scale": scale,
            "reason": reason,
            "current_progress_m": float(sample.get("estimated_progress_m", 0.0)),
            "nose_asymmetry": float(sample.get("nose_asymmetry", 0.0)),
            "force_n": float(sample.get("delta_force_n", 0.0)),
            "previous_correction_center": [float(v) for v in self._retained_center],
        }
        self.leadin_axis_decision_rows.append(row)
        return axis, scale, reason, residuals

    def _start_leadin_recovery(self, obs: V40Observation, seat: np.ndarray, source_reason: str) -> None:
        self._leadin_recovery_count += 1
        cfg = self._leadin_recovery_config()
        current = np.array(obs.stage_qpos[:6], dtype=float)
        unload = current.copy()
        unload[0] -= float(cfg.get("unload_x_m", 0.0015))
        sample = self._safe_sample(obs)
        self._leadin_recovery = {
            "cycle": self._leadin_recovery_count,
            "start_time_s": round(float(obs.time_s), 6),
            "source_reason": source_reason,
            "start_sample": sample,
            "seat_target": [float(v) for v in (seat + self._policy_offset())],
            "unload_target": [float(v) for v in unload],
            "baseline_unload_target": [float(v) for v in unload],
            "retained_center_before": [float(v) for v in self._retained_center],
            "candidates": {},
            "x_dither_m": float(cfg.get("x_dither_m", 0.0010)),
        }
        self._leadin_recovery_samples = []
        self._set_state("LEADIN_RECOVERY_UNLOAD", obs)

    def _prepare_leadin_triplet(self, obs: V40Observation) -> None:
        rec = self._leadin_recovery
        axis, scale, reason, residuals = self._leadin_axis_from_residuals(obs)
        self._leadin_axis_attempts[axis] = int(self._leadin_axis_attempts.get(axis, 0)) + 1
        delta = stage_delta(axis, scale)
        baseline = np.array(rec["baseline_unload_target"], dtype=float)
        rec.update(
            {
                "axis": axis,
                "scale": scale,
                "axis_reason": reason,
                "residuals": {key: float(value) for key, value in residuals.items()},
                "delta": [float(v) for v in delta],
                "baseline_unload_target": [float(v) for v in baseline],
                "negative_unload_target": [float(v) for v in baseline - delta],
                "positive_unload_target": [float(v) for v in baseline + delta],
                "candidates": {},
            }
        )

    def _leadin_candidate_targets(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        rec = self._leadin_recovery
        unload = np.array(rec[f"{name}_unload_target"], dtype=float)
        load = unload.copy()
        load[0] += float(rec["x_dither_m"])
        return unload, load

    def _leadin_candidate_step(self, obs: V40Observation, name: str, next_state: str) -> tuple[np.ndarray, str]:
        rec = self._leadin_recovery
        cfg = self._leadin_recovery_config()
        unload, load = self._leadin_candidate_targets(name)
        candidate = rec.setdefault("candidates", {}).setdefault(name, {"samples": []})
        phase = candidate.get("phase", "move_unload")
        timeout_s = float(cfg.get("move_timeout_s", 1.2))
        if phase == "move_unload":
            if self._stage_converged(obs, unload, tol=0.0015) or obs.time_s - self._state_enter_time >= timeout_s:
                candidate["unload_qpos_before"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "move_load"
                candidate["phase_time_s"] = float(obs.time_s)
            return unload, f"leadin_{name}_move_unload"
        if phase == "move_load":
            if self._stage_converged(obs, load, tol=0.0015) or float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= timeout_s:
                candidate["load_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "hold_load"
                candidate["phase_time_s"] = float(obs.time_s)
                self._leadin_recovery_samples = []
            return load, f"leadin_{name}_move_load"
        if phase == "hold_load":
            self._leadin_recovery_samples.append(self._safe_sample(obs))
            if (
                float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= float(cfg.get("hold_s", 0.12))
                and len(self._leadin_recovery_samples) >= int(cfg.get("minimum_samples", 5))
            ):
                candidate["samples"] = list(self._leadin_recovery_samples)
                candidate["aggregate"] = robust_aggregate(self._leadin_recovery_samples)
                candidate["hold_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                candidate["phase"] = "return_unload"
                candidate["phase_time_s"] = float(obs.time_s)
            return load, f"leadin_{name}_hold_load"
        if self._stage_converged(obs, unload, tol=0.0015) or float(obs.time_s) - float(candidate.get("phase_time_s", self._state_enter_time)) >= timeout_s:
            candidate["unload_qpos_after"] = [float(v) for v in obs.stage_qpos[:6]]
            candidate["force_unloaded"] = self._safe_sample(obs)["delta_force_n"] <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
            candidate["achieved_x_dither_m"] = float(candidate.get("load_qpos", [0.0])[0]) - float(candidate.get("unload_qpos_before", [0.0])[0])
            self._set_state(next_state, obs)
        return unload, f"leadin_{name}_return_unload"

    def leadin_recovery_score(self, aggregate: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, float]:
        def scalar(row: dict[str, Any], key: str, field: str = "median", default: float = 0.0) -> float:
            value = row.get(key, default)
            if isinstance(value, dict):
                return float(value.get(field, value.get("median", default)))
            return float(value)

        base = baseline or {}
        progress = scalar(aggregate, "estimated_progress_m")
        base_progress = scalar(base, "estimated_progress_m")
        force = scalar(aggregate, "force_peak_n", "max")
        base_force = scalar(base, "force_peak_n", "max")
        lr_touch = scalar(aggregate, "signed_lr_touch_n")
        tb_touch = scalar(aggregate, "signed_tb_touch_n")
        torque_y = scalar(aggregate, "delta_torque_y_nm")
        torque_z = scalar(aggregate, "delta_torque_z_nm")
        base_lr_touch = scalar(base, "signed_lr_touch_n")
        base_tb_touch = scalar(base, "signed_tb_touch_n")
        base_torque_y = scalar(base, "delta_torque_y_nm")
        base_torque_z = scalar(base, "delta_torque_z_nm")
        grip = float(aggregate.get("grip_valid_fraction", 1.0 if aggregate.get("grip_valid") else 0.0))
        failed_unload = 1.0 if aggregate.get("_force_unloaded") is False else 0.0
        repeated_axis_penalty = float(aggregate.get("_repeated_axis_penalty", 0.0))
        progress_response = progress - base_progress
        centering_error = abs(lr_touch) + abs(tb_touch) + 0.5 * (abs(torque_y) + abs(torque_z))
        baseline_centering_error = abs(base_lr_touch) + abs(base_tb_touch) + 0.5 * (abs(base_torque_y) + abs(base_torque_z))
        centering_response = baseline_centering_error - centering_error
        force_penalty = max(0.0, force - base_force) * 0.15
        grip_penalty = max(0.0, 0.8 - grip)
        unload_failure_penalty = failed_unload
        score = (
            10.0 * centering_response
            + 100.0 * progress_response
            - force_penalty
            - grip_penalty
            - repeated_axis_penalty
            - unload_failure_penalty
        )
        return {
            "score": float(score),
            "progress": float(progress),
            "progress_response": float(progress_response),
            "force": float(force),
            "force_penalty": float(force_penalty),
            "baseline_centering_error": float(baseline_centering_error),
            "centering_error": float(centering_error),
            "centering_response": float(centering_response),
            "signed_lr_touch_n": float(lr_touch),
            "signed_tb_touch_n": float(tb_touch),
            "delta_torque_y_nm": float(torque_y),
            "delta_torque_z_nm": float(torque_z),
            "grip_fraction": float(grip),
            "grip_penalty": float(grip_penalty),
            "repeated_axis_penalty": float(repeated_axis_penalty),
            "failed_unload": float(failed_unload),
            "unload_failure_penalty": float(unload_failure_penalty),
        }

    def _finish_leadin_triplet(self, obs: V40Observation) -> None:
        rec = self._leadin_recovery
        cfg = self._leadin_recovery_config()
        baseline = dict(rec["candidates"].get("baseline", {}).get("aggregate", {}))
        baseline["_force_unloaded"] = bool(rec["candidates"].get("baseline", {}).get("force_unloaded", False))
        baseline_score = self.leadin_recovery_score(baseline, baseline)
        scores: dict[str, dict[str, float]] = {"baseline": baseline_score}
        eligible: dict[str, bool] = {}
        x_amplitudes: dict[str, float] = {}
        for name in ("baseline", "negative", "positive"):
            cand = rec["candidates"].get(name, {})
            aggregate = dict(cand.get("aggregate", {}))
            aggregate["_force_unloaded"] = bool(cand.get("force_unloaded", False))
            aggregate["_repeated_axis_penalty"] = 0.05 * max(0, int(self._leadin_axis_attempts.get(str(rec.get("axis")), 1)) - 1)
            scores[name] = self.leadin_recovery_score(aggregate, baseline)
            x_amplitudes[name] = float(cand.get("achieved_x_dither_m", 0.0))
            eligible[name] = bool(
                int(aggregate.get("sample_count", 0)) >= int(cfg.get("minimum_samples", 5))
                and float(cand.get("achieved_x_dither_m", 0.0)) >= 0.00035
                and cand.get("force_unloaded", False)
                and float(aggregate.get("grip_valid_fraction", 0.0)) > 0.6
                and float(aggregate.get("force_peak_n", {}).get("max", 999.0)) <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
            )
        achieved_values = list(x_amplitudes.values())
        equal_x = bool(all(name in rec["candidates"] for name in ("baseline", "negative", "positive")) and float(rec.get("x_dither_m", 0.0)) > 0.0)
        selected = "baseline"
        accept_reason = "no_candidate_improved_leadin_progress_or_load"
        if equal_x:
            choices = []
            for name in ("negative", "positive"):
                detail = scores[name]
                progress_ok = detail["progress_response"] >= float(cfg.get("minimum_progress_improvement_m", 0.00015))
                centering_ok = detail["centering_response"] > float(cfg.get("minimum_centering_response", 0.01))
                strong_centering_regression = detail["centering_response"] < -float(cfg.get("strong_centering_regression", 0.02))
                if eligible.get(name) and (centering_ok or progress_ok) and not strong_centering_regression and detail["score"] > baseline_score["score"]:
                    choices.append(name)
            if choices:
                selected = max(choices, key=lambda name: scores[name]["score"])
                accept_reason = "candidate_improved_leadin_centering" if scores[selected]["centering_response"] > 0.01 else "candidate_improved_leadin_progress_without_centering_regression"
        old_center = np.array(self._retained_center, dtype=float)
        proposed = old_center.copy()
        if selected != "baseline":
            sign = -1.0 if selected == "negative" else 1.0
            proposed = self._clamp_center(old_center + float(cfg.get("apply_beta", 0.8)) * sign * stage_delta(str(rec["axis"]), float(rec["scale"])))
        row = {
            "simulation_time_s": round(float(obs.time_s), 6),
            "cycle": int(rec.get("cycle", 0)),
            "source_reason": rec.get("source_reason"),
            "axis": rec.get("axis"),
            "scale": rec.get("scale"),
            "x_dither_m": rec.get("x_dither_m"),
            "achieved_x_dither_m": x_amplitudes,
            "achieved_x_dither_spread_m": max(achieved_values) - min(achieved_values) if achieved_values else 0.0,
            "commanded_equal_x_dither": True,
            "equal_x_dither": equal_x,
            "unload_between_candidates": True,
            "scores": {name: {key: round(float(value), 8) for key, value in detail.items()} for name, detail in scores.items()},
            "candidate_eligible": eligible,
            "selected_direction": selected,
            "commit": selected != "baseline",
            "rollback": selected == "baseline",
            "retained_center_before": rec.get("retained_center_before"),
            "retained_center_after": [float(v) for v in (proposed if selected != "baseline" else old_center)],
            "proposed_center": [float(v) for v in proposed],
            "reason": accept_reason,
        }
        rec["decision"] = row
        rec["selected_direction"] = selected
        rec["proposed_center"] = [float(v) for v in proposed]
        self.leadin_recovery_rows.append(row)
        score_row = {
            "simulation_time_s": row["simulation_time_s"],
            "cycle": row["cycle"],
            "axis": row.get("axis"),
            "baseline_centering_error": scores["baseline"]["centering_error"],
            "negative_centering_error": scores.get("negative", {}).get("centering_error", 0.0),
            "positive_centering_error": scores.get("positive", {}).get("centering_error", 0.0),
            "baseline_progress": scores["baseline"]["progress"],
            "negative_progress": scores.get("negative", {}).get("progress", 0.0),
            "positive_progress": scores.get("positive", {}).get("progress", 0.0),
            "selected_direction": selected,
            "reason": accept_reason,
            "selected_centering_response": scores[selected]["centering_response"],
            "selected_progress_response": scores[selected]["progress_response"],
        }
        self.leadin_candidate_score_rows.append(score_row)
        self.candidate_acceptance_rows.append({**row, "leadin_recovery": True})

    def _leadin_apply_target(self, obs: V40Observation) -> np.ndarray:
        rec = self._leadin_recovery
        if "decision" not in rec:
            self._finish_leadin_triplet(obs)
        selected = rec.get("selected_direction", "baseline")
        target = np.array(rec.get(f"{selected}_unload_target", rec["baseline_unload_target"]), dtype=float)
        if selected == "baseline" or self._stage_converged(obs, target, tol=0.0015) or obs.time_s - self._state_enter_time >= 0.5:
            if selected != "baseline":
                self._retained_center = np.array(rec["proposed_center"], dtype=float)
                self._last_correction_tick = self._control_tick
            self._set_state("LEADIN_RECOVERY_RETRY_INSERT", obs)
        return target

    def _start_terminal_grip_stabilization(self, obs: V40Observation, source_reason: str) -> None:
        self._terminal_grip_stabilized_this_episode = True
        self._terminal_grip_stabilization_before = self._safe_sample(obs)
        self._terminal_grip_stabilization_target = np.array(obs.stage_qpos[:6], dtype=float)
        self._terminal_grip_stabilization_source_reason = source_reason
        self._set_state("TERMINAL_GRIP_STABILIZE", obs)

    def _finish_terminal_grip_stabilization(self, obs: V40Observation) -> None:
        before = self._terminal_grip_stabilization_before or {}
        after = self._safe_sample(obs)
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        before_touch = before.get("fingertip_touch", {}) if isinstance(before.get("fingertip_touch"), dict) else {}
        non_thumb_before = sum(1 for digit, value in before_touch.items() if digit != "thumb" and float(value) >= float(thresholds[digit])) if before_touch else 0
        non_thumb_after = sum(1 for digit, value in obs.fingertip_touch.items() if digit != "thumb" and float(value) >= float(thresholds[digit]))
        thumb_before = float(before_touch.get("thumb", 0.0)) >= float(thresholds["thumb"]) if before_touch else False
        thumb_after = float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])
        force_safe = bool(after.get("delta_force_n", 999.0) <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0)))
        accepted = bool(self._terminal_regrip_ok(obs) and force_safe)
        self.terminal_grip_stabilization_rows.append(
            {
                "time_s": round(float(obs.time_s), 6),
                "source_reason": getattr(self, "_terminal_grip_stabilization_source_reason", "near_depth_interlock_invalid"),
                "active_fingers_before": int(non_thumb_before),
                "active_fingers_after": int(non_thumb_after),
                "thumb_touch_before": bool(thumb_before),
                "thumb_touch_after": bool(thumb_after),
                "fingertip_touch_before": before_touch,
                "fingertip_touch_after": {key: float(value) for key, value in obs.fingertip_touch.items()},
                "pin_key_before": {
                    "pin": before.get("seat_pin_compression", {}),
                    "key_margin": before.get("key_interlock_margin"),
                },
                "pin_key_after": {
                    "pin": after.get("seat_pin_compression", {}),
                    "key_margin": after.get("key_interlock_margin"),
                },
                "force_n": float(after.get("delta_force_n", 0.0)),
                "accepted": accepted,
                "rejected": not accepted,
                "reason": "terminal_grip_stabilized" if accepted else "terminal_grip_stabilization_failed",
            }
        )
        self._terminal_grip_stabilization_before = None
        self._terminal_grip_stabilization_target = None

    def _start_terminal_interlock_recovery(self, obs: V40Observation, seat: np.ndarray) -> None:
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

    def _prepare_terminal_x_reseat(self, obs: V40Observation, reason: str, summary: dict[str, float]) -> None:
        rec = self._terminal_interlock
        cfg = self._terminal_recovery_config()
        self._terminal_x_reseat_count += 1
        command = min(float(cfg.get("progressive_x_increment_m", 0.0006)), float(cfg.get("max_x_reseat_command_m", 0.003)))
        current = np.array(obs.stage_qpos[:6], dtype=float)
        force_high = float(self._safe_sample(obs).get("delta_force_n", 0.0)) > 0.65 * float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        pin_values = [summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")]
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        asymmetric = (max(pin_values) - min(pin_values)) > 0.5 * max(threshold, 1e-6)
        unload = np.array(rec["unload_target"], dtype=float) if (force_high or asymmetric) else current.copy()
        load = unload.copy()
        load[0] += command
        rec.update(
            {
                "axis": "X_RESEAT",
                "axis_reason": reason,
                "axis_summary": summary,
                "scale": command,
                "x_reseat_cycle": self._terminal_x_reseat_count,
                "x_reseat_command_m": command,
                "progressive_x_increment_index": 0,
                "progressive_x_cumulative_achieved_m": 0.0,
                "progressive_x_attempted_cumulative_m": 0.0,
                "progressive_x_no_improve_count": 0,
                "progressive_x_start_center": [float(v) for v in self._retained_center],
                "progressive_x_reference_qpos": [float(v) for v in unload],
                "progressive_x_previous_safe_center": [float(v) for v in self._retained_center],
                "progressive_x_previous_safe_target": [float(v) for v in current],
                "progressive_x_previous_min_seat": min(pin_values),
                "progressive_x_previous_key_margin": summary["key_margin"],
                "x_reseat_unload_target": [float(v) for v in unload],
                "x_reseat_load_target": [float(v) for v in load],
                "x_reseat_before_sample": self._safe_sample(obs),
                "x_reseat_samples": [],
            }
        )
        if self.axis_decision_rows:
            self.axis_decision_rows[-1]["selected_scale"] = command
        self._terminal_interlock_samples = []

    def _finish_terminal_x_reseat(self, obs: V40Observation) -> None:
        rec = self._terminal_interlock
        cfg = self._terminal_recovery_config()
        before = rec.get("x_reseat_before_sample", {})
        after = self._safe_sample(obs)
        before_summary = self._terminal_pin_summary(before)
        after_summary = self._terminal_pin_summary(after)
        min_before = min(before_summary[k] for k in ("upper_left", "upper_right", "lower_left", "lower_right"))
        min_after = min(after_summary[k] for k in ("upper_left", "upper_right", "lower_left", "lower_right"))
        step_start = rec.get("progressive_step_start_qpos") or rec.get("x_reseat_unload_qpos", [0.0])
        achieved = float(obs.stage_qpos[0]) - float(step_start[0])
        attempted_cumulative = max(0.0, float(rec.get("progressive_x_attempted_cumulative_m", 0.0)) + max(0.0, achieved))
        cumulative = max(0.0, float(rec.get("progressive_x_cumulative_achieved_m", 0.0)) + max(0.0, achieved))
        samples = rec.get("x_reseat_samples", [])
        force_peak = max([float(sample.get("force_peak_n", 0.0)) for sample in samples] + [float(after.get("force_peak_n", 0.0))])
        grip_before = bool(before.get("grip_valid", False))
        grip_after = bool(after.get("grip_valid", False))
        terminal_grip_after = self._terminal_regrip_ok(obs)
        grip_valid = bool(all(sample.get("grip_valid", False) for sample in samples) and grip_after)
        min_required = float(cfg.get("min_achieved_x_reseat_m", 0.0005))
        min_improvement = float(cfg.get("progressive_x_min_improvement", 0.015))
        eps = float(cfg.get("strict_x_acceptance_eps", 0.005))
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        seat_regressed = min_after < min_before - eps
        near_seated = min_before >= float(cfg.get("x_depth_spatial_probe_fraction", 0.8)) * threshold
        key_improved = after_summary["key_margin"] >= before_summary["key_margin"] + eps
        key_preserved = after_summary["key_margin"] >= before_summary["key_margin"] - eps
        seat_improved = min_after >= min_before + min_improvement
        interlock_valid = bool(after.get("interlock_valid"))
        deepening_improvement = bool(seat_improved and key_preserved)
        near_threshold_preservation = bool(near_seated and not seat_regressed and key_improved)
        improved = bool(interlock_valid or deepening_improvement or near_threshold_preservation)
        force_safe = force_peak <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        needs_regrip = bool(achieved >= min_required and force_safe and not (grip_valid or terminal_grip_after))
        accepted = bool(achieved >= min_required and improved and force_safe and (grip_valid or terminal_grip_after))
        if seat_regressed and not interlock_valid:
            accepted = False
            needs_regrip = False
        reserve = float(cfg.get("progressive_x_max_cumulative_m", cfg.get("max_x_reseat_command_m", 0.003)))
        hard_reserve = float(cfg.get("max_x_reseat_command_m", 0.003))
        if accepted and attempted_cumulative > min(reserve, hard_reserve) + 1e-9:
            accepted = False
            needs_regrip = False
        previous_center = np.array(rec.get("progressive_x_previous_safe_center", self._retained_center), dtype=float)
        start_center = np.array(rec.get("progressive_x_start_center", previous_center), dtype=float)
        stopped_reason = "continue"
        rec["progressive_x_attempted_cumulative_m"] = attempted_cumulative
        if accepted:
            self._retained_center = np.array(self._retained_center, dtype=float)
            self._retained_center[0] = float(np.clip(start_center[0] + attempted_cumulative, 0.0, hard_reserve))
            rec["progressive_x_previous_safe_center"] = [float(v) for v in self._retained_center]
            rec["progressive_x_previous_safe_target"] = [float(v) for v in obs.stage_qpos[:6]]
            rec["progressive_x_cumulative_achieved_m"] = attempted_cumulative
            rec["progressive_x_previous_min_seat"] = min_after
            rec["progressive_x_previous_key_margin"] = after_summary["key_margin"]
            rec["progressive_x_no_improve_count"] = 0
            if interlock_valid:
                stopped_reason = "combined_interlock_valid"
            elif int(rec.get("progressive_x_increment_index", 0)) + 1 >= int(cfg.get("progressive_x_max_increments", 4)):
                stopped_reason = "max_progressive_x_increments"
            elif cumulative >= min(reserve, hard_reserve) - 1e-9:
                stopped_reason = "max_progressive_x_reserve"
            else:
                stopped_reason = "continue"
        else:
            no_improve = int(rec.get("progressive_x_no_improve_count", 0)) + 1
            rec["progressive_x_no_improve_count"] = no_improve
            self._retained_center = previous_center.copy()
            stopped_reason = "needs_regrip" if needs_regrip else "no_safe_progressive_x_improvement"
        rollback_needed = bool(not accepted and achieved >= min_required and force_safe)
        row = {
            "simulation_time_s": round(float(obs.time_s), 6),
            "case_cycle": int(rec.get("cycle", 0)),
            "cycle": int(self._terminal_x_reseat_count),
            "increment_index": int(rec.get("progressive_x_increment_index", 0)),
            "commanded_x_dither_m": float(rec.get("x_reseat_command_m", 0.0)),
            "requested_increment_m": float(rec.get("x_reseat_command_m", 0.0)),
            "achieved_x_dither_m": achieved,
            "achieved_increment_m": achieved,
            "cumulative_achieved_m": attempted_cumulative,
            "before_pin_compressions": {key: before_summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")},
            "after_pin_compressions": {key: after_summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")},
            "before_key_margin": before_summary["key_margin"],
            "after_key_margin": after_summary["key_margin"],
            "key_before": before_summary["key_margin"],
            "key_after": after_summary["key_margin"],
            "before_min_seat": min_before,
            "after_min_seat": min_after,
            "min_seat_before": min_before,
            "min_seat_after": min_after,
            "force_peak": force_peak,
            "force_peak_n": force_peak,
            "grip_before": grip_before,
            "grip_after": bool(grip_after or terminal_grip_after),
            "grip_valid": grip_valid,
            "terminal_regrip_ok": terminal_grip_after,
            "pending_regrip": needs_regrip,
            "force_safe": force_safe,
            "accepted": accepted,
            "accepted_x_seat_regression": bool(accepted and seat_regressed),
            "rejected": not accepted,
            "interlock_valid": interlock_valid,
            "stopped_reason": stopped_reason,
            "stage_x_before": float(step_start[0]) if step_start else None,
            "stage_x_after": float(obs.stage_qpos[0]),
            "seat_target_x": float(rec.get("seat_target", [0.0])[0]),
            "unload_target_x": float(rec.get("x_reseat_unload_target", [0.0])[0]),
            "load_target_x": float(rec.get("x_reseat_load_target", [0.0])[0]),
            "retained_center_before": [float(v) for v in previous_center],
            "retained_center_after": [float(v) for v in self._retained_center],
            "estimated_progress_before": float(before.get("estimated_progress_m", 0.0)),
            "estimated_progress_after": float(after.get("estimated_progress_m", 0.0)),
            "rollback_triggered": rollback_needed,
            "rollback_status": "pending" if rollback_needed else "not-needed",
            "reason": (
                "progressive_x_advance_combined_interlock_valid"
                if accepted and interlock_valid
                else "progressive_x_advance_deepened_seat_preserved_key"
                if accepted and deepening_improvement
                else "progressive_x_advance_near_threshold_key_gain_without_seat_regression"
                if accepted
                else "progressive_x_needs_terminal_regrip_before_rejection"
                if needs_regrip
                else "progressive_x_rejected_seat_regression"
                if seat_regressed
                else "progressive_x_no_safe_physical_improvement"
                if achieved >= min_required
                else "progressive_x_achieved_motion_below_minimum"
            ),
        }
        if not grip_after and terminal_grip_after:
            thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
            non_thumb_after = sum(
                1
                for digit, value in obs.fingertip_touch.items()
                if digit != "thumb" and float(value) >= float(thresholds[digit])
            )
            thumb_after = bool(float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"]))
            self.terminal_regrip_events.append(
                {
                    "case_cycle": int(rec.get("cycle", 0)),
                    "time_s": round(float(obs.time_s), 6),
                    "active_fingers_before": int(non_thumb_after),
                    "active_fingers_after": int(non_thumb_after),
                    "thumb_touch_before": thumb_after,
                    "thumb_touch_after": thumb_after,
                    "pin_compression_before": before.get("seat_pin_compression", {}),
                    "pin_compression_after": after.get("seat_pin_compression", {}),
                    "accepted": True,
                    "rejected": False,
                    "reason": "terminal_retained_grip_path_allowed_x_advance",
                }
            )
        next_action = "continue"
        threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        if needs_regrip:
            next_action = "regrip"
        elif accepted and stopped_reason == "continue":
            next_action = "continue"
        elif accepted:
            next_action = "verify"
        elif rollback_needed:
            next_action = "rollback"
        elif (
            force_safe
            and achieved >= 0.0
            and int(rec.get("progressive_x_increment_index", 0)) + 1 < int(cfg.get("progressive_x_max_increments", 4))
            and attempted_cumulative < min(float(cfg.get("progressive_x_max_cumulative_m", hard_reserve)), hard_reserve) - 1e-9
            and int(rec.get("progressive_x_no_improve_count", 0)) < int(cfg.get("progressive_x_no_improve_limit", 2))
        ):
            next_action = "continue"
        elif min_after >= float(cfg.get("x_depth_spatial_probe_fraction", 0.8)) * threshold:
            next_action = "spatial"
        elif min_after < float(cfg.get("x_depth_terminate_fraction", 0.5)) * threshold:
            next_action = "terminate"
        elif int(rec.get("progressive_x_no_improve_count", 0)) >= int(cfg.get("progressive_x_no_improve_limit", 2)):
            next_action = "spatial"
        else:
            next_action = "continue"
        rec["x_reseat_next_action"] = next_action
        rec["x_reseat_post_rollback_action"] = (
            "spatial"
            if min_after >= float(cfg.get("x_depth_spatial_probe_fraction", 0.8)) * threshold
            else "terminate"
            if min_after < float(cfg.get("x_depth_terminate_fraction", 0.5)) * threshold
            else "continue"
        )
        rec["x_reseat_rollback_target"] = [float(v) for v in np.array(rec.get("progressive_x_previous_safe_target", obs.stage_qpos[:6]), dtype=float)]
        rec["regrip_target"] = [float(v) for v in obs.stage_qpos[:6]]
        rec["x_reseat_row"] = row
        self.x_reseat_rows.append(row)
        self.progressive_x_advance_rows.append(row)
        self.candidate_acceptance_rows.append(
            {
                "simulation_time_s": round(float(obs.time_s), 6),
                "cycle": int(rec.get("cycle", 0)),
                "axis": "X_RESEAT",
                "scale": float(rec.get("x_reseat_command_m", 0.0)),
                "reason": rec.get("axis_reason"),
                "x_reseat": True,
                "achieved_x_dither_m": {"x_reseat": achieved},
                "commit": accepted,
                "rollback": not accepted,
                "selected_direction": "positive_x" if accepted else "baseline",
                "scores": {
                    "before_min_seat": min_before,
                    "after_min_seat": min_after,
                    "before_key_margin": before_summary["key_margin"],
                    "after_key_margin": after_summary["key_margin"],
                },
                "rejected_reason": None if accepted else row["reason"],
            }
        )

    def _finish_terminal_x_rollback(self, obs: V40Observation) -> None:
        rec = self._terminal_interlock
        row = rec.get("x_reseat_row", {})
        rollback = self._safe_sample(obs)
        rollback_summary = self._terminal_pin_summary(rollback)
        previous_center = np.array(rec.get("progressive_x_previous_safe_center", self._retained_center), dtype=float)
        self._retained_center = previous_center.copy()
        target = np.array(rec.get("x_reseat_rollback_target", obs.stage_qpos[:6]), dtype=float)
        force_unload = float(rollback.get("force_peak_n", 0.0)) <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
        status = "PASS" if (self._stage_converged(obs, target, tol=0.0012) or force_unload) else "FAIL"
        row["rollback_triggered"] = True
        row["rollback_status"] = status
        row["retained_center_after"] = [float(v) for v in self._retained_center]
        event = {
            "case_cycle": int(rec.get("cycle", 0)),
            "simulation_time_s": round(float(obs.time_s), 6),
            "before_target_qpos": rec.get("progressive_step_start_qpos") or rec.get("x_reseat_unload_qpos"),
            "rejected_target_qpos": rec.get("x_reseat_load_target"),
            "rollback_target_qpos": rec.get("x_reseat_rollback_target"),
            "rollback_actual_qpos": [float(v) for v in obs.stage_qpos[:6]],
            "min_seat_before": float(row.get("min_seat_before", 0.0) or 0.0),
            "min_seat_after_rejected": float(row.get("min_seat_after", 0.0) or 0.0),
            "min_seat_after_rollback": min(rollback_summary[key] for key in ("upper_left", "upper_right", "lower_left", "lower_right")),
            "key_before": float(row.get("key_before", 0.0) or 0.0),
            "key_after_rejected": float(row.get("key_after", 0.0) or 0.0),
            "key_after_rollback": rollback_summary["key_margin"],
            "force_unload": force_unload,
            "retained_center_before": row.get("retained_center_before"),
            "retained_center_after": [float(v) for v in self._retained_center],
            "status": status,
        }
        self.x_rollback_events.append(event)

    def _prepare_next_progressive_x_increment(self, obs: V40Observation) -> None:
        rec = self._terminal_interlock
        cfg = self._terminal_recovery_config()
        rec["progressive_x_increment_index"] = int(rec.get("progressive_x_increment_index", 0)) + 1
        command = min(float(cfg.get("progressive_x_increment_m", 0.0006)), float(cfg.get("max_x_reseat_command_m", 0.003)))
        reference = np.array(rec.get("progressive_x_reference_qpos", rec.get("x_reseat_unload_qpos", obs.stage_qpos[:6])), dtype=float)
        start = np.array(obs.stage_qpos[:6], dtype=float)
        load = reference.copy()
        load[0] += command * (int(rec.get("progressive_x_increment_index", 0)) + 1)
        rec["x_reseat_command_m"] = command
        rec["x_reseat_unload_target"] = [float(v) for v in start]
        rec["progressive_step_start_qpos"] = [float(v) for v in start]
        rec["x_reseat_load_target"] = [float(v) for v in load]
        rec["x_reseat_before_sample"] = self._safe_sample(obs)
        rec["x_reseat_samples"] = []
        self._terminal_interlock_samples = []

    def _finish_terminal_regrip(self, obs: V40Observation) -> None:
        rec = self._terminal_interlock
        row = rec.get("x_reseat_row", {})
        before = self._terminal_regrip_before or {}
        after = self._safe_sample(obs)
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        before_touch = before.get("fingertip_touch", {}) if isinstance(before.get("fingertip_touch"), dict) else {}
        non_thumb_before = sum(1 for digit, value in before_touch.items() if digit != "thumb" and float(value) >= float(thresholds[digit])) if before else 0
        non_thumb_after = sum(1 for digit, value in obs.fingertip_touch.items() if digit != "thumb" and float(value) >= float(thresholds[digit]))
        thumb_before = bool(float(before_touch.get("thumb", 0.0)) >= float(thresholds["thumb"]))
        thumb_after = bool(float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"]))
        ok = self._terminal_regrip_ok(obs)
        force_safe = bool(after.get("delta_force_n", 999.0) <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0)))
        accepted = bool(ok and force_safe)
        event = {
            "case_cycle": int(rec.get("cycle", 0)),
            "time_s": round(float(obs.time_s), 6),
            "active_fingers_before": int(non_thumb_before),
            "active_fingers_after": int(non_thumb_after),
            "thumb_touch_before": thumb_before,
            "thumb_touch_after": thumb_after,
            "pin_compression_before": before.get("seat_pin_compression", {}),
            "pin_compression_after": after.get("seat_pin_compression", {}),
            "accepted": accepted,
            "rejected": not accepted,
            "reason": "terminal_regrip_restored_grip" if accepted else "terminal_regrip_failed",
        }
        self.terminal_regrip_events.append(event)
        row["pending_regrip"] = False
        row["regrip_attempted"] = True
        row["regrip_accepted"] = accepted
        row["grip_after"] = accepted
        if accepted:
            cfg = self._terminal_recovery_config()
            hard_reserve = float(cfg.get("max_x_reseat_command_m", 0.003))
            start_center = np.array(rec.get("progressive_x_start_center", rec.get("progressive_x_previous_safe_center", self._retained_center)), dtype=float)
            achieved = max(0.0, float(row.get("achieved_increment_m", row.get("achieved_x_dither_m", 0.0)) or 0.0))
            cumulative = max(0.0, float(rec.get("progressive_x_attempted_cumulative_m", 0.0)))
            if cumulative <= 0.0:
                cumulative = achieved
            self._retained_center = start_center.copy()
            self._retained_center[0] = float(np.clip(start_center[0] + cumulative, 0.0, hard_reserve))
            rec["progressive_x_previous_safe_center"] = [float(v) for v in self._retained_center]
            rec["progressive_x_previous_safe_target"] = [float(v) for v in obs.stage_qpos[:6]]
            rec["progressive_x_cumulative_achieved_m"] = cumulative
            row["cumulative_achieved_m"] = cumulative
            row["accepted"] = True
            row["rejected"] = False
            row["reason"] = "progressive_x_advance_accepted_after_terminal_regrip"
            max_increments = int(cfg.get("progressive_x_max_increments", 4))
            reserve = min(float(cfg.get("progressive_x_max_cumulative_m", hard_reserve)), hard_reserve)
            if bool(row.get("interlock_valid")):
                rec["x_reseat_next_action"] = "verify"
            elif int(row.get("increment_index", 0)) + 1 < max_increments and cumulative < reserve - 1e-9:
                rec["x_reseat_next_action"] = "continue"
            else:
                rec["x_reseat_next_action"] = "verify"
        else:
            row["accepted"] = False
            row["rejected"] = True
            rec["x_reseat_next_action"] = "terminate"
        self._terminal_regrip_before = None
        self._terminal_regrip_target = None

    def _prepare_terminal_interlock_triplet(self, obs: V40Observation, axis: str | None = None, reason: str | None = None, summary: dict[str, float] | None = None) -> None:
        rec = self._terminal_interlock
        if axis is None or reason is None or summary is None:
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

    def _terminal_candidate_step(self, obs: V40Observation, name: str, next_state: str) -> tuple[np.ndarray, str]:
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

    def _terminal_score_vector(self, sample_or_aggregate: dict[str, Any]) -> dict[str, Any]:
        aggregate = sample_or_aggregate
        pins = aggregate.get("seat_pin_compression_median") or aggregate.get("seat_pin_compression", {})
        ul = float(pins.get("upper_left", 0.0))
        ur = float(pins.get("upper_right", 0.0))
        ll = float(pins.get("lower_left", 0.0))
        lr = float(pins.get("lower_right", 0.0))
        min_seat = min(ul, ur, ll, lr)
        spread = max(ul, ur, ll, lr) - min_seat
        lr_diff = abs(0.5 * (ul + ll) - 0.5 * (ur + lr))
        upper_lower_diff = abs(0.5 * (ul + ur) - 0.5 * (ll + lr))
        diagonal = abs((ul + lr) - (ur + ll))
        def scalar(key: str, field: str = "median", default: float = 0.0) -> float:
            value = aggregate.get(key, default)
            if isinstance(value, dict):
                return float(value.get(field, value.get("median", default)))
            return float(value)
        key_signal = scalar("key_interlock_margin")
        force = scalar("force_peak_n", "max")
        grip = float(aggregate.get("grip_valid_fraction", 1.0 if aggregate.get("grip_valid") else 0.0))
        progress = scalar("estimated_progress_m")
        interlock_fraction = float(aggregate.get("interlock_valid_fraction", 1.0 if aggregate.get("interlock_valid") else 0.0))
        pin_velocity = scalar("seat_pin_max_abs_velocity", "max")
        seat_threshold = float(self.config.get("contact_cloud_pins", {}).get("min_seat_compression", 0.0))
        key_threshold = float(self.config.get("contact_cloud_pins", {}).get("min_key_compression", 0.0))
        return {
            "pins": {"upper_left": ul, "upper_right": ur, "lower_left": ll, "lower_right": lr},
            "min_seat": min_seat,
            "min_seat_margin": min_seat - seat_threshold,
            "key_signal": key_signal,
            "key_margin": key_signal - key_threshold,
            "spread": spread,
            "left_right_imbalance": lr_diff,
            "upper_lower_imbalance": upper_lower_diff,
            "diagonal_imbalance": diagonal,
            "force": force,
            "grip_fraction": grip,
            "progress": progress,
            "interlock_valid_fraction": interlock_fraction,
            "pin_velocity": pin_velocity,
        }

    def terminal_interlock_score(self, sample_or_aggregate: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, Any]:
        vector = self._terminal_score_vector(sample_or_aggregate)
        base = self._terminal_score_vector(baseline or {})
        progress_response = vector["progress"] - base["progress"]
        force_penalty_start = float(self._terminal_recovery_config().get("force_penalty_n", 18.0))
        max_pin_velocity = float(self.config.get("contact_cloud_pins", {}).get("max_velocity_mps", 0.02))
        failed_unload = bool(sample_or_aggregate.get("_force_unloaded") is False)
        score = (
            5.0 * vector["min_seat_margin"]
            + 4.0 * vector["key_margin"]
            + 1.5 * vector["interlock_valid_fraction"]
            + 8.0 * progress_response
            + 0.5 * vector["grip_fraction"]
            - 2.0 * vector["spread"]
            - 1.5 * vector["left_right_imbalance"]
            - 1.5 * vector["upper_lower_imbalance"]
            - 1.0 * vector["diagonal_imbalance"]
            - 3.0 * max(0.0, -vector["key_margin"])
            - 0.05 * max(0.0, vector["force"] - force_penalty_start)
            - 2.0 * max(0.0, vector["pin_velocity"] - max_pin_velocity)
            - (1.0 if failed_unload else 0.0)
        )
        return {
            **vector,
            "progress_response": progress_response,
            "failed_unload": failed_unload,
            "score": score,
        }

    def _terminal_candidate_can_beat_baseline(self, candidate: dict[str, Any], baseline: dict[str, Any]) -> tuple[bool, str]:
        eps = 1e-6
        if candidate["min_seat"] < baseline["min_seat"] - eps:
            return False, "candidate_min_seat_below_baseline"
        if candidate["key_margin"] >= baseline["key_margin"] - eps:
            return True, "candidate_key_margin_not_lower"
        all_pins_improve = all(candidate["pins"][key] >= baseline["pins"][key] - eps for key in candidate["pins"])
        if all_pins_improve and candidate["key_margin"] >= 0.0:
            return True, "all_seat_pins_improve_and_key_above_threshold"
        return False, "candidate_key_margin_below_baseline"

    def _terminal_aggregate_score(self, aggregate: dict[str, Any]) -> float:
        # Kept for compatibility with old callers; V40 terminal selection uses
        # terminal_interlock_score with explicit baseline guards.
        return float(self.terminal_interlock_score(aggregate, None)["score"])

    def _terminal_interlock_apply_target(self, obs: V40Observation) -> np.ndarray:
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

    def _finish_terminal_interlock_triplet(self, obs: V40Observation) -> None:
        rec = self._terminal_interlock
        cfg = self._terminal_recovery_config()
        score_details: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        valid: dict[str, bool] = {}
        guard_reasons: dict[str, str] = {}
        x_amplitudes: dict[str, float] = {}
        baseline_aggregate = dict(rec["candidates"].get("baseline", {}).get("aggregate", {}))
        baseline_aggregate["_force_unloaded"] = bool(rec["candidates"].get("baseline", {}).get("force_unloaded", False))
        baseline_score_detail = self.terminal_interlock_score(baseline_aggregate, baseline_aggregate)
        for name in ("baseline", "negative", "positive"):
            cand = rec["candidates"].get(name, {})
            aggregate = dict(cand.get("aggregate", {}))
            aggregate["_force_unloaded"] = bool(cand.get("force_unloaded", False))
            detail = self.terminal_interlock_score(aggregate, baseline_aggregate)
            score_details[name] = detail
            scores[name] = float(detail["score"])
            x_amplitudes[name] = float(cand.get("achieved_x_dither_m", 0.0))
            valid[name] = bool(
                int(aggregate.get("sample_count", 0)) >= int(cfg.get("minimum_samples", 5))
                and float(aggregate.get("grip_valid_fraction", 0.0)) > 0.8
                and float(aggregate.get("force_peak_n", {}).get("max", 999.0)) <= float(self.config.get("contact_cloud_pins", {}).get("max_force_n", 18.0))
                and cand.get("force_unloaded", False)
            )
            guard_reasons[name] = "physical_cycle_complete" if valid[name] else "candidate_window_ineligible"
        baseline_score = scores.get("baseline", -99.0)
        margin = float(cfg.get("score_margin", 0.01))
        x_tol = 0.00008
        achieved_values = list(x_amplitudes.values())
        equal_x = bool(achieved_values and max(achieved_values) - min(achieved_values) <= x_tol)
        selected = "baseline"
        if equal_x:
            choices = []
            for name in ("negative", "positive"):
                beats_baseline, guard_reason = self._terminal_candidate_can_beat_baseline(score_details[name], baseline_score_detail)
                guard_reasons[name] = guard_reason
                if valid.get(name) and beats_baseline and scores[name] >= baseline_score + margin:
                    choices.append(name)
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
            "terminal_interlock_score": {key: {field: (round(float(value), 8) if isinstance(value, (int, float)) else value) for field, value in detail.items() if field != "pins"} for key, detail in score_details.items()},
            "candidate_eligible": valid,
            "candidate_guard_reasons": guard_reasons,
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
        for name in ("baseline", "negative", "positive"):
            detail = score_details.get(name, {})
            self.terminal_candidate_score_rows.append(
                {
                    "simulation_time_s": row["simulation_time_s"],
                    "cycle": row["cycle"],
                    "axis": row.get("axis"),
                    "candidate": name,
                    "score": scores.get(name),
                    "baseline_score": baseline_score,
                    "eligible": valid.get(name, False),
                    "guard_reason": guard_reasons.get(name),
                    "selected": selected == name,
                    "min_seat": detail.get("min_seat"),
                    "min_seat_margin": detail.get("min_seat_margin"),
                    "key_margin": detail.get("key_margin"),
                    "interlock_valid_fraction": detail.get("interlock_valid_fraction"),
                    "progress_response": detail.get("progress_response"),
                    "grip_fraction": detail.get("grip_fraction"),
                    "spread": detail.get("spread"),
                    "left_right_imbalance": detail.get("left_right_imbalance"),
                    "upper_lower_imbalance": detail.get("upper_lower_imbalance"),
                    "diagonal_imbalance": detail.get("diagonal_imbalance"),
                    "force": detail.get("force"),
                    "pin_velocity": detail.get("pin_velocity"),
                    "failed_unload": detail.get("failed_unload"),
                }
            )

    def _seat_evidence_ok(self, obs: V40Observation) -> bool:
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
            "mouth_boundary_pose_safe": bool(not self._mouth_boundary_sweep_succeeded()),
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

    def _jam_detected(self, obs: V40Observation) -> bool:
        if not self.config.get("jam_backoff", {}).get("enabled", True):
            return False
        if obs.time_s - self._state_enter_time < 0.20:
            return False
        sample = self._safe_sample(obs)
        target = self._target_stage("bridge_nominal_seat_stage") + self._policy_offset()
        advancing = float(target[0]) > float(obs.stage_qpos[0]) + 0.001
        load_rise = sample["delta_compliance_x_m"] > float(self.config.get("jam_backoff", {}).get("min_compliance_x_m", 0.0015)) or sample["delta_force_n"] > float(self.config.get("jam_backoff", {}).get("min_force_n", 25.0))
        return bool(advancing and load_rise)

    def _begin_probe(self, obs: V40Observation, contact: np.ndarray) -> None:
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
            self.axis_decision_rows[-1]["selected_axis"] = axis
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

    def _probe_step(self, obs: V40Observation) -> tuple[np.ndarray, str]:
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

    def _hold_done(self, obs: V40Observation) -> bool:
        return bool(
            obs.time_s - self._state_enter_time >= float(self.config["probe_search"]["hold_time_s"])
            and len(self._window_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _probe_timed_out(self, obs: V40Observation) -> bool:
        return bool(obs.time_s - self._state_enter_time >= float(self.config["probe_search"].get("move_timeout_s", 1.5)))

    def _probe_persistent(self, key: str, condition: bool) -> bool:
        counts = self._probe.setdefault("reach_counts", {})
        counts[key] = int(counts.get(key, 0)) + 1 if condition else 0
        return counts[key] >= 2

    def _finish_unreached_probe(self, obs: V40Observation, reason: str) -> None:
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

    def _select_probe(self, obs: V40Observation) -> None:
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
        obs: V40Observation,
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

    def _candidate_verification_done(self, obs: V40Observation) -> bool:
        return bool(
            self._verification_start_time is not None
            and obs.time_s - self._verification_start_time >= float(self.config.get("candidate_acceptance", {}).get("verification_hold_s", self.config["probe_search"]["hold_time_s"]))
            and len(self._verification_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _finish_candidate_verification(self, obs: V40Observation) -> None:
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

    def _maybe_jam_or_advance_after_rejection(self, obs: V40Observation, row: dict[str, Any]) -> None:
        threshold = float(self.config["probe_search"]["minimum_improvement_margin"])
        epsilon = float(self.config.get("jam_backoff", {}).get("score_epsilon", threshold))
        if self.uses_probe_scores and self._consecutive_no_improve_probes >= 2 and float(row.get("improvement_margin", 0.0)) < epsilon and self._jam_retry_count < 2:
            self._start_probe_jam_backoff(obs)
            row["rejected_reason"] = "two_consecutive_probe_score_stalls_triggered_jam_backoff"
        else:
            self._advance_after_probe_selection(obs)

    def _advance_after_probe_selection(self, obs: V40Observation) -> None:
        max_triplets = self.max_probe_triplets if self.max_probe_triplets is not None else int(self.config["probe_search"].get("max_initial_triplets", 6))
        if self._probe_index >= max_triplets:
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._begin_probe(obs, self._target_stage("bridge_contact_stage"))

    def _start_axial_diagnostic(self, obs: V40Observation, contact: np.ndarray) -> None:
        self._axial_diagnostic_reference = np.array(obs.stage_qpos[:6], dtype=float)
        if np.linalg.norm(self._axial_diagnostic_reference - contact) > 0.006:
            self._axial_diagnostic_reference = contact.copy()
        amplitude = float(self.config.get("axial_diagnostic", {}).get("x_dither_m", 0.0005))
        self._axial_diagnostic_target = self._axial_diagnostic_reference.copy()
        self._axial_diagnostic_target[0] += amplitude
        self._axial_diagnostic_samples = []
        self._axial_diagnostic_used = True
        self._set_state("AXIAL_DIAGNOSTIC_LOAD", obs)

    def _finish_axial_diagnostic(self, obs: V40Observation) -> bool:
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

    def _start_probe_jam_backoff(self, obs: V40Observation) -> None:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        self._jam_backoff_target = current.copy()
        self._jam_backoff_target[0] -= 0.0015
        self._jam_retry_count += 1
        policy_reset = self._policy.apply_jam_penalty(self.config) if self.uses_probe_scores else None
        if policy_reset is not None:
            self.policy_updates.append({"jam_policy_reset": policy_reset, "time_s": round(float(obs.time_s), 6)})
        self._jam_resume_probe_index = self._probe_index + 1
        self._set_state("JAM_BACKOFF", obs)

    def _start_axial_jam_backoff(self, obs: V40Observation) -> None:
        current = np.array(obs.stage_qpos[:6], dtype=float)
        self._jam_backoff_target = current.copy()
        self._jam_backoff_target[0] -= 0.0015
        self._jam_retry_count += 1
        policy_reset = self._policy.apply_jam_penalty(self.config) if self.uses_probe_scores else None
        if policy_reset is not None:
            self.policy_updates.append({"jam_policy_reset": policy_reset, "time_s": round(float(obs.time_s), 6)})
        self._jam_resume_probe_index = getattr(self, "_probe_index", 0)
        self._set_state("JAM_BACKOFF", obs)


class V40OpenLoopInsertionBaseline(V40BaseController):
    controller_name = v40_names.OPEN_LOOP


class V40SensorBlindProbeAblation(V40BaseController):
    controller_name = v40_names.SENSOR_BLIND_ABLATION
    executes_probe_motion = True
    uses_probe_scores = False
    max_probe_triplets = 1


class V40PhysicalProbeController(V40BaseController):
    controller_name = v40_names.TACTILE_PROBE
    executes_probe_motion = True
    uses_probe_scores = True
