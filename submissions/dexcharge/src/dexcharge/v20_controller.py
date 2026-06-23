from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from . import v20_names
from .bridge_grip_supervisor import BridgeGripSupervisor
from .grasp_controller import RateLimiter
from .v20_observation import V20Observation
from .v20_probe import probe_sequence, robust_aggregate, score_candidate, stage_delta


@dataclass(frozen=True)
class V20Command:
    ctrl: np.ndarray
    state: str
    reason: str


class V20BaseController:
    controller_name = "V20BaseController"
    uses_probe_scores = False
    executes_probe_motion = False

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
        self._contact_persistence_s = 0.0
        self._seat_persistence_s = 0.0

    def initial_ctrl(self) -> np.ndarray:
        return self._last_ctrl.copy()

    def _set_state(self, state: str, obs: V20Observation, reason: str = "") -> None:
        if state != self.state:
            self.state = state
            self._state_enter_time = obs.time_s
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.bridge_config["controller"][key], dtype=float)

    def _stage_converged(self, obs: V20Observation, target: np.ndarray, tol: float = 0.003) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        err = qpos - target
        return bool(np.max(np.abs(err[:3])) <= tol and np.max(np.abs(err[3:])) <= np.deg2rad(2.0) and np.max(np.abs(qvel)) <= 0.035)

    def _active_fingers(self, obs: V20Observation) -> int:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return sum(1 for digit, value in obs.fingertip_touch.items() if float(value) >= float(thresholds[digit]))

    def _grip_ok(self, obs: V20Observation) -> bool:
        thresholds = self.bridge_config["controller"]["evaluator_touch_activation_n"]
        return self._active_fingers(obs) >= 4 and float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])

    def _apply_grip(self, ctrl: np.ndarray, obs: V20Observation) -> None:
        if self.state in v20_names.TERMINAL_STATES:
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

    def _capture_contact_baseline(self, obs: V20Observation) -> None:
        self._contact_baseline = {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": dict(obs.nose_touch),
        }

    def _safe_sample(self, obs: V20Observation) -> dict[str, Any]:
        baseline = self._contact_baseline or {
            "wrist_force": np.array(obs.wrist_force, dtype=float),
            "wrist_torque": np.array(obs.wrist_torque, dtype=float),
            "compliance": np.array(obs.compliance_qpos[:6], dtype=float),
            "nose": {},
        }
        force_delta = float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - baseline["wrist_force"]))
        torque_delta = float(np.linalg.norm(np.array(obs.wrist_torque, dtype=float) - baseline["wrist_torque"]))
        compliance_delta = np.array(obs.compliance_qpos[:6], dtype=float) - baseline["compliance"]
        nose = {key: float(obs.nose_touch.get(key, 0.0)) for key in v20_names.NOSE_CHANNELS}
        total = sum(nose.values())
        asym = 0.0
        if total > 1e-9:
            asym = (abs(nose["left"] - nose["right"]) + abs(nose["top"] - nose["bottom"])) / total
        return {
            "estimated_progress_m": float(obs.estimated_progress_m),
            "delta_force_n": force_delta,
            "delta_torque_nm": torque_delta,
            "delta_compliance_x_m": float(abs(compliance_delta[0])),
            "delta_compliance_yz_m": float(np.linalg.norm(compliance_delta[1:3])),
            "force_peak_n": force_delta,
            "nose_touch": nose,
            "nose_total_n": total,
            "nose_asymmetry": asym,
            "grip_valid": self._grip_ok(obs),
            "stage_qpos": [float(v) for v in obs.stage_qpos[:6]],
            "stage_qvel": [float(v) for v in obs.stage_qvel[:6]],
        }

    def _contact_evidence_count(self, obs: V20Observation) -> int:
        sample = self._safe_sample(obs)
        cfg = self.config["contact"]
        return (
            int(sample["nose_total_n"] > float(cfg["nose_noise_n"]))
            + int(sample["delta_force_n"] > float(cfg["delta_force_n"]))
            + int(sample["delta_torque_nm"] > float(cfg["delta_torque_nm"]))
            + int(sample["delta_compliance_x_m"] > float(cfg["delta_compliance_x_m"]))
            + int(sample["delta_compliance_yz_m"] > float(cfg["delta_compliance_yz_m"]))
        )

    def step(self, obs: V20Observation) -> V20Command:
        ctrl = self._last_ctrl.copy()
        target = np.array(ctrl[:6], dtype=float)
        preinsert = self._target_stage("bridge_preinsert_stage")
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        reason = "hold"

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
            elif self._contact_evidence_count(obs) >= 2:
                self._contact_persistence_s += float(self.config["simulation"]["control_dt_s"])
                if self._contact_persistence_s >= float(self.config["contact"]["persistence_s"]):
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
            if self._contact_evidence_count(obs) >= 2:
                self._contact_persistence_s += float(self.config["simulation"]["control_dt_s"])
                if self._contact_persistence_s >= float(self.config["contact"]["persistence_s"]):
                    self._set_state("CONTACT_CONFIRM", obs)
                    reason = "raster_contact_confirmed"
            elif obs.time_s - self._state_enter_time > 3.2:
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "bounded_contact_raster_failed"
        elif self.state == "CONTACT_CONFIRM":
            target = contact
            if self.executes_probe_motion:
                self._begin_probe(obs, contact)
                reason = "begin_physical_probe"
            else:
                self._set_state("AXIAL_INSERT", obs)
                reason = "open_loop_no_probe"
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
        elif self.state == "AXIAL_INSERT":
            target = seat + getattr(self, "_retained_center", np.zeros(6, dtype=float))
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_insert"
            elif self._stage_converged(obs, target):
                self._set_state("SEAT_MONITOR", obs)
                self._seat_persistence_s = 0.0
                reason = "seat_target_reached"
        elif self.state == "JAM_BACKOFF":
            target = contact.copy()
            target[0] -= 0.0015
            if obs.time_s - self._state_enter_time >= 0.25:
                self.jam_events.append({"time_s": round(float(obs.time_s), 6), "event": "physical_x_backoff"})
                self._set_state("AXIAL_INSERT", obs)
                reason = "jam_backoff_unloaded"
        elif self.state == "SEAT_MONITOR":
            target = seat + getattr(self, "_retained_center", np.zeros(6, dtype=float))
            if self._seat_evidence_ok(obs):
                self._seat_persistence_s += float(self.config["simulation"]["control_dt_s"])
            else:
                self._seat_persistence_s = 0.0
            if self._seat_persistence_s >= float(self.config["seat_monitor"]["continuous_s"]):
                if self.controller_name == v20_names.TACTILE_PROBE:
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
        return V20Command(ctrl=ctrl, state=self.state, reason=reason)

    def _seat_evidence_ok(self, obs: V20Observation) -> bool:
        sample = self._safe_sample(obs)
        cfg = self.config["seat_monitor"]
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        return bool(
            self._grip_ok(obs)
            and sample["estimated_progress_m"] >= float(cfg["estimated_progress_threshold_m"])
            and np.max(np.abs(qvel)) <= float(cfg["max_stage_velocity"])
            and sample["delta_force_n"] <= float(cfg["stable_wrench_n"])
            and sample["nose_asymmetry"] <= float(cfg["max_nose_asymmetry"])
            and self.state != "JAM_BACKOFF"
        )

    def _begin_probe(self, obs: V20Observation, contact: np.ndarray) -> None:
        self._retained_center = getattr(self, "_retained_center", np.zeros(6, dtype=float))
        self._probe_sequence = getattr(self, "_probe_sequence", probe_sequence(self.config))
        self._probe_index = getattr(self, "_probe_index", 0)
        if self._probe_index >= len(self._probe_sequence):
            self._set_state("AXIAL_INSERT", obs)
            return
        axis, scale = self._probe_sequence[self._probe_index]
        delta = stage_delta(axis, scale)
        baseline = contact + self._retained_center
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
        }
        self._window_samples: list[dict[str, Any]] = []
        self._set_state("PROBE_MOVE_NEGATIVE", obs)

    def _probe_step(self, obs: V20Observation) -> tuple[np.ndarray, str]:
        probe = self._probe
        state = self.state
        if state == "PROBE_MOVE_NEGATIVE":
            target = probe["negative_target"]
            if self._stage_converged(obs, target, tol=0.0015):
                probe["measured"]["negative_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["negative_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                self._window_samples = []
                self._set_state("PROBE_HOLD_NEGATIVE", obs)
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
            if self._stage_converged(obs, target, tol=0.0015):
                probe["measured"]["baseline1_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["baseline1_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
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
            if self._stage_converged(obs, target, tol=0.0015):
                probe["measured"]["positive_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["positive_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                self._window_samples = []
                self._set_state("PROBE_HOLD_POSITIVE", obs)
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
            if self._stage_converged(obs, target, tol=0.0015):
                probe["measured"]["baseline2_qpos"] = [float(v) for v in obs.stage_qpos[:6]]
                probe["measured"]["baseline2_error"] = [float(a - b) for a, b in zip(obs.stage_qpos[:6], target)]
                self._set_state("PROBE_SELECT", obs)
            return target, "return_baseline_after_positive"
        self._select_probe(obs)
        if self._probe_index >= len(self._probe_sequence):
            self._set_state("AXIAL_INSERT", obs)
        else:
            self._begin_probe(obs, self._target_stage("bridge_contact_stage"))
        return self._target_stage("bridge_contact_stage") + self._retained_center, "select_probe_candidate"

    def _hold_done(self, obs: V20Observation) -> bool:
        return bool(
            obs.time_s - self._state_enter_time >= float(self.config["probe_search"]["hold_time_s"])
            and len(self._window_samples) >= int(self.config["probe_search"]["minimum_hold_samples"])
        )

    def _select_probe(self, obs: V20Observation) -> None:
        probe = self._probe
        baseline = probe["windows"].get("baseline", {})
        negative = probe["windows"].get("negative", {})
        positive = probe["windows"].get("positive", {})
        scores = {
            "negative": score_candidate(negative, baseline),
            "baseline": score_candidate(baseline, baseline),
            "positive": score_candidate(positive, baseline),
        }
        selected = "baseline"
        best_side = "positive" if scores["positive"] >= scores["negative"] else "negative"
        margin = scores[best_side] - scores["baseline"]
        if self.uses_probe_scores and margin >= float(self.config["probe_search"]["minimum_improvement_margin"]):
            selected = best_side
            direction = 1.0 if selected == "positive" else -1.0
            delta = stage_delta(str(probe["axis"]), float(probe["scale"])) * direction
            self._retained_center = self._retained_center + delta
        self.probe_triplets.append(
            {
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
                "selected_direction": selected,
                "retained_center_after": [float(v) for v in self._retained_center],
                "improvement_margin": round(float(margin), 8),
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
                "physical_probe_reached": all(name in probe["measured"] for name in ("negative_qpos", "baseline1_qpos", "positive_qpos", "baseline2_qpos")),
                "rejected_reason": None if selected != "baseline" else "no safe-observation score improvement above margin or sensor-blind ablation",
            }
        )
        self._probe_index += 1


class V20OpenLoopInsertionBaseline(V20BaseController):
    controller_name = v20_names.OPEN_LOOP


class V20SensorBlindProbeAblation(V20BaseController):
    controller_name = v20_names.SENSOR_BLIND_ABLATION
    executes_probe_motion = True
    uses_probe_scores = False


class V20PhysicalProbeController(V20BaseController):
    controller_name = v20_names.TACTILE_PROBE
    executes_probe_motion = True
    uses_probe_scores = True
