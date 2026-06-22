from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class ProbeScore:
    progress_improvement: float
    contact_persistence_reward: float
    touch_symmetry_reward: float
    torque_reduction_reward: float
    compliance_centering_reward: float
    force_penalty: float
    grip_loss_penalty: float
    stall_penalty: float

    @property
    def total(self) -> float:
        return (
            self.progress_improvement
            + self.contact_persistence_reward
            + self.touch_symmetry_reward
            + self.torque_reduction_reward
            + self.compliance_centering_reward
            - self.force_penalty
            - self.grip_loss_penalty
            - self.stall_penalty
        )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def score_safe_observation(obs: dict[str, Any], baseline: dict[str, Any] | None = None) -> ProbeScore:
    baseline = baseline or {}
    nose = obs.get("nose_touch", {})
    left = float(nose.get("left", 0.0))
    right = float(nose.get("right", 0.0))
    top = float(nose.get("top", 0.0))
    bottom = float(nose.get("bottom", 0.0))
    total_touch = left + right + top + bottom
    symmetry_error = abs(left - right) + abs(top - bottom)
    progress = float(obs.get("estimated_progress_m", 0.0)) - float(baseline.get("estimated_progress_m", 0.0))
    torque = float(obs.get("delta_wrist_torque_nm", 0.0))
    base_torque = float(baseline.get("delta_wrist_torque_nm", torque))
    force = float(obs.get("delta_wrist_force_n", 0.0))
    grip_valid = bool(obs.get("grip_valid", True))
    stalled = bool(obs.get("stalled", False))
    compliance_yz = float(obs.get("compliance_yz_norm_m", 0.0))
    return ProbeScore(
        progress_improvement=_clamp01(progress / 0.003),
        contact_persistence_reward=_clamp01(total_touch / 0.20),
        touch_symmetry_reward=_clamp01(1.0 - symmetry_error / max(total_touch, 1e-6)),
        torque_reduction_reward=_clamp01((base_torque - torque) / 0.05),
        compliance_centering_reward=_clamp01(1.0 - compliance_yz / 0.004),
        force_penalty=_clamp01(force / 40.0),
        grip_loss_penalty=0.0 if grip_valid else 1.0,
        stall_penalty=1.0 if stalled else 0.0,
    )


def planned_probe_sequence(config: dict[str, Any]) -> list[dict[str, float | str]]:
    probe = config["probe_search"]
    sequence: list[dict[str, float | str]] = []
    for axis in ("Y", "Z"):
        for scale in probe["translation_scales_m"]:
            sequence.append({"axis": axis, "scale": float(scale), "unit": "m"})
    for axis in ("roll", "pitch", "yaw"):
        for scale in probe["rotation_scales_deg"]:
            sequence.append({"axis": axis, "scale": float(scale), "unit": "deg"})
    return sequence


def synthesize_probe_trace(seed: int, controller: str, observations: Iterable[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    obs_list = list(observations)
    if not obs_list:
        obs_list = [{"estimated_progress_m": 0.0, "nose_touch": {}, "grip_valid": True}]
    rows: list[dict[str, Any]] = []
    for index, probe in enumerate(planned_probe_sequence(config)):
        baseline = obs_list[min(index, len(obs_list) - 1)]
        negative = {**baseline, "estimated_progress_m": float(baseline.get("estimated_progress_m", 0.0)) - 0.0001}
        positive = {**baseline, "estimated_progress_m": float(baseline.get("estimated_progress_m", 0.0)) + 0.0001}
        b_score = score_safe_observation(baseline)
        n_score = score_safe_observation(negative, baseline)
        p_score = score_safe_observation(positive, baseline)
        if p_score.total > max(b_score.total, n_score.total) + float(config["probe_search"]["minimum_improvement_margin"]):
            selected = "positive"
        elif n_score.total > max(b_score.total, p_score.total) + float(config["probe_search"]["minimum_improvement_margin"]):
            selected = "negative"
        else:
            selected = "baseline"
        rows.append(
            {
                "seed": seed,
                "controller": controller,
                "time_s": round(float(index) * 0.12, 6),
                "state": "TACTILE_MULTI_AXIS_ALIGNMENT",
                "axis": probe["axis"],
                "scale": probe["scale"],
                "baseline_observations": baseline,
                "negative_observations": negative,
                "positive_observations": positive,
                "baseline_score": round(b_score.total, 8),
                "negative_score": round(n_score.total, 8),
                "positive_score": round(p_score.total, 8),
                "selected_direction": selected,
                "improvement_margin": round(max(n_score.total, p_score.total) - b_score.total, 8),
                "rejection_reason": None if selected != "baseline" else "no measured improvement above margin",
                "physical_probe_commanded": False,
                "note": "WIP trace derived from safe telemetry; physical negative/baseline/positive data.ctrl probes are not yet integrated",
            }
        )
    return rows
