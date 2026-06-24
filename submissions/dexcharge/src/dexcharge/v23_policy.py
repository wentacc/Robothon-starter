from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .v20_probe import AXES, stage_delta


@dataclass
class PolicyState:
    axis_weights: dict[str, float] = field(default_factory=lambda: {axis: 0.0 for axis in AXES})
    axis_confidence: dict[str, float] = field(default_factory=lambda: {axis: 0.2 for axis in AXES})
    probe_success_history: list[dict[str, Any]] = field(default_factory=list)
    contact_stability_score: float = 0.2
    jam_penalty_map: dict[str, float] = field(default_factory=lambda: {axis: 1.0 for axis in AXES})
    exploration_variance: float = 1.0

    def offset_vector(self, config: dict[str, Any]) -> np.ndarray:
        limits = config.get("policy_state", {})
        max_yz = float(config["probe_search"].get("max_yz_correction_m", 0.0035))
        max_rp = np.deg2rad(float(config["probe_search"].get("max_roll_pitch_correction_deg", 3.0)))
        max_yaw = np.deg2rad(float(config["probe_search"].get("max_yaw_correction_deg", 5.0)))
        vector = np.zeros(6, dtype=float)
        for axis, weight in self.axis_weights.items():
            if axis in {"Y", "Z"}:
                clipped = float(np.clip(weight, -max_yz, max_yz))
                vector += stage_delta(axis, clipped)
            elif axis in {"roll", "pitch"}:
                clipped = float(np.clip(weight, -max_rp, max_rp))
                vector += stage_delta(axis, np.rad2deg(clipped))
            elif axis == "yaw":
                clipped = float(np.clip(weight, -max_yaw, max_yaw))
                vector += stage_delta(axis, np.rad2deg(clipped))
        scale = float(limits.get("trajectory_scale", 1.0))
        return vector * scale

    def dominant_axis(self) -> str:
        return max(self.axis_weights, key=lambda axis: abs(float(self.axis_weights[axis])))

    def contact_update(self, sample: dict[str, Any], config: dict[str, Any]) -> None:
        cfg = config.get("policy_state", {})
        contact_threshold = float(config["contact"]["nose_noise_n"])
        contact = float(sample.get("nose_total_n", 0.0))
        force = float(sample.get("delta_force_n", 0.0))
        torque = float(sample.get("delta_torque_nm", 0.0))
        stable = 1.0 if contact > contact_threshold or force > float(config["contact"]["delta_force_n"]) or torque > float(config["contact"]["delta_torque_nm"]) else 0.0
        ema = float(cfg.get("confidence_ema", 0.25))
        self.contact_stability_score = (1.0 - ema) * self.contact_stability_score + ema * stable
        if stable <= 0.0:
            self.exploration_variance = min(float(cfg.get("max_exploration_variance", 3.0)), self.exploration_variance + float(cfg.get("no_contact_exploration_step", 0.15)))
        else:
            self.exploration_variance = max(1.0, self.exploration_variance * float(cfg.get("contact_exploration_decay", 0.92)))

    def update_from_probe(
        self,
        *,
        axis: str,
        scale: float,
        scores: dict[str, float],
        negative_reached: bool,
        positive_reached: bool,
        grip_valid_fraction: float,
        contact_stability: float,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = config.get("policy_state", {})
        raw_delta_score = float(scores.get("positive", -10.0)) - float(scores.get("negative", -10.0))
        delta_clip = float(cfg.get("score_delta_clip", 1.0))
        delta_score = float(np.clip(raw_delta_score, -delta_clip, delta_clip))
        alpha_translation = float(cfg.get("alpha_translation_m", 0.00055))
        alpha_rotation = np.deg2rad(float(cfg.get("alpha_rotation_deg", 0.55)))
        alpha = alpha_translation if axis in {"Y", "Z"} else alpha_rotation
        reach_scale = 0.0
        if positive_reached and negative_reached:
            reach_scale = 1.0
        elif positive_reached or negative_reached:
            reach_scale = 0.55
        grip_scale = max(0.0, min(1.0, grip_valid_fraction))
        policy_delta = alpha * delta_score * reach_scale * grip_scale * self.exploration_variance
        if axis in self.jam_penalty_map:
            policy_delta *= float(self.jam_penalty_map[axis])
        before = float(self.axis_weights[axis])
        self.axis_weights[axis] = before + policy_delta
        ema = float(cfg.get("confidence_ema", 0.25))
        stability = max(0.0, min(1.0, contact_stability)) * grip_scale * (1.0 if (positive_reached or negative_reached) else 0.25)
        self.axis_confidence[axis] = (1.0 - ema) * float(self.axis_confidence[axis]) + ema * stability
        record = {
            "axis": axis,
            "scale": scale,
            "score_negative": float(scores.get("negative", -10.0)),
            "score_baseline": float(scores.get("baseline", -10.0)),
            "score_positive": float(scores.get("positive", -10.0)),
            "raw_delta_score_pos_minus_neg": raw_delta_score,
            "delta_score_pos_minus_neg": delta_score,
            "policy_delta": policy_delta,
            "axis_weight_before": before,
            "axis_weight_after": float(self.axis_weights[axis]),
            "axis_confidence_after": float(self.axis_confidence[axis]),
            "contact_stability": float(contact_stability),
            "exploration_variance": float(self.exploration_variance),
        }
        self.probe_success_history.append(record)
        return record

    def apply_jam_penalty(self, config: dict[str, Any]) -> dict[str, Any]:
        cfg = config.get("policy_state", {})
        axis = self.dominant_axis()
        weight_before = float(self.axis_weights[axis])
        penalty = float(cfg.get("jam_axis_weight_decay", 0.45))
        self.axis_weights[axis] *= penalty
        self.jam_penalty_map[axis] *= penalty
        self.exploration_variance = min(float(cfg.get("max_exploration_variance", 3.0)), self.exploration_variance + float(cfg.get("jam_exploration_boost", 0.35)))
        return {
            "dominant_axis": axis,
            "axis_weight_before": weight_before,
            "axis_weight_after": float(self.axis_weights[axis]),
            "axis_penalty_after": float(self.jam_penalty_map[axis]),
            "exploration_variance": float(self.exploration_variance),
        }
