from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np


AXES = ("Y", "Z", "roll", "pitch", "yaw")


def probe_sequence(config: dict[str, Any], case: str = "") -> list[tuple[str, float]]:
    translation = [float(v) for v in config["probe_search"]["translation_scales_m"]]
    rotation = [float(v) for v in config["probe_search"]["rotation_scales_deg"]]
    if case.startswith("y_"):
        axes = ("Y",)
    elif case.startswith("z_"):
        axes = ("Z",)
    elif case.startswith("roll_"):
        axes = ("roll",)
    elif case.startswith("pitch_"):
        axes = ("pitch",)
    elif case.startswith("yaw_"):
        axes = ("yaw",)
    elif case.startswith("corner_"):
        axes = ("Y", "Z")
    else:
        axes = AXES
    out: list[tuple[str, float]] = []
    for axis in axes:
        scales = translation if axis in {"Y", "Z"} else rotation
        out.extend((axis, scale) for scale in scales)
    return out


def stage_delta(axis: str, scale: float) -> np.ndarray:
    out = np.zeros(6, dtype=float)
    if axis == "Y":
        out[1] = scale
    elif axis == "Z":
        out[2] = scale
    elif axis == "roll":
        out[3] = np.deg2rad(scale)
    elif axis == "pitch":
        out[4] = np.deg2rad(scale)
    elif axis == "yaw":
        out[5] = np.deg2rad(scale)
    else:
        raise KeyError(axis)
    return out


def robust_aggregate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"sample_count": 0}
    keys = ("estimated_progress_m", "delta_force_n", "delta_torque_nm", "force_peak_n", "nose_total_n", "nose_asymmetry")
    out: dict[str, Any] = {"sample_count": len(samples)}
    for key in keys:
        values = [float(sample.get(key, 0.0)) for sample in samples]
        values_sorted = sorted(values)
        q1 = values_sorted[len(values_sorted) // 4]
        q3 = values_sorted[(3 * len(values_sorted)) // 4]
        out[key] = {
            "median": float(median(values)),
            "iqr": float(q3 - q1),
            "max": float(max(values)),
        }
    channels = ("left", "right", "top", "bottom", "key")
    out["nose_touch_median_n"] = {
        channel: float(median([float(sample.get("nose_touch", {}).get(channel, 0.0)) for sample in samples]))
        for channel in channels
    }
    out["grip_valid_fraction"] = sum(1 for sample in samples if sample.get("grip_valid", False)) / len(samples)
    return out


@dataclass(frozen=True)
class ScoreCalibration:
    progress_m: tuple[float, float] = (-0.001, 0.004)
    touch_n: tuple[float, float] = (0.0, 0.20)
    torque_nm: tuple[float, float] = (0.0, 0.08)
    compliance_m: tuple[float, float] = (0.0, 0.004)
    force_n: tuple[float, float] = (0.0, 40.0)


def _norm(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))


def score_candidate(aggregate: dict[str, Any], baseline: dict[str, Any], calib: ScoreCalibration = ScoreCalibration()) -> float:
    progress = aggregate.get("estimated_progress_m", {}).get("median", 0.0) - baseline.get("estimated_progress_m", {}).get("median", 0.0)
    nose = aggregate.get("nose_touch_median_n", {})
    left = float(nose.get("left", 0.0))
    right = float(nose.get("right", 0.0))
    top = float(nose.get("top", 0.0))
    bottom = float(nose.get("bottom", 0.0))
    key = float(nose.get("key", 0.0))
    total = left + right + top + bottom + key
    lr_sym = 1.0 - min(1.0, abs(left - right) / max(left + right, 1e-6))
    tb_sym = 1.0 - min(1.0, abs(top - bottom) / max(top + bottom, 1e-6))
    force = aggregate.get("force_peak_n", {}).get("max", 0.0)
    torque = aggregate.get("delta_torque_nm", {}).get("median", 0.0)
    baseline_torque = baseline.get("delta_torque_nm", {}).get("median", torque)
    grip = float(aggregate.get("grip_valid_fraction", 0.0))
    return (
        0.22 * _norm(progress, *calib.progress_m)
        + 0.18 * _norm(total, *calib.touch_n)
        + 0.16 * lr_sym
        + 0.16 * tb_sym
        + 0.10 * _norm(max(0.0, baseline_torque - torque), *calib.torque_nm)
        + 0.18 * grip
        - 0.24 * _norm(force, *calib.force_n)
    )
