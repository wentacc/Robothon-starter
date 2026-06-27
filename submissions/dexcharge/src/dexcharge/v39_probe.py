from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np


AXES = ("Y", "Z", "roll", "pitch", "yaw")
AXIS_INDEX = {"Y": 1, "Z": 2, "roll": 3, "pitch": 4, "yaw": 5}


def probe_sequence(config: dict[str, Any], axes: tuple[str, ...] | list[str] | None = None) -> list[tuple[str, float]]:
    translation = [float(v) for v in config["probe_search"]["translation_scales_m"]]
    rotation = [float(v) for v in config["probe_search"]["rotation_scales_deg"]]
    selected_axes = tuple(axes) if axes is not None else AXES
    selected_axes = tuple(axis for axis in selected_axes if axis in AXES)
    if not selected_axes:
        selected_axes = AXES
    out: list[tuple[str, float]] = []
    for index in range(max(len(translation), len(rotation))):
        for axis in selected_axes:
            scales = translation if axis in {"Y", "Z"} else rotation
            if index < len(scales):
                out.append((axis, scales[index]))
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
    keys = (
        "estimated_progress_m",
        "delta_force_n",
        "delta_torque_nm",
        "delta_torque_x_nm",
        "delta_torque_y_nm",
        "delta_torque_z_nm",
        "delta_compliance_y_m",
        "delta_compliance_z_m",
        "force_peak_n",
        "nose_total_n",
        "nose_asymmetry",
        "signed_lr_touch_n",
        "signed_tb_touch_n",
        "seat_touch_total",
        "seat_touch_centroid_y",
        "seat_touch_centroid_z",
        "seat_touch_spread",
        "seat_touch_active_regions",
        "seat_touch_change_from_baseline",
        "seat_touch_upper_left",
        "seat_touch_upper_right",
        "seat_touch_lower_left",
        "seat_touch_lower_right",
        "seat_pin_min_compression",
        "seat_pin_spread",
        "seat_pin_left_right_diff",
        "seat_pin_upper_lower_diff",
        "key_interlock_margin",
        "interlock_valid",
    )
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
    out["seat_pin_compression_median"] = {
        channel: float(median([float(sample.get("seat_pin_compression", {}).get(channel, 0.0)) for sample in samples]))
        for channel in ("upper_left", "upper_right", "lower_left", "lower_right", "key")
    }
    pin_velocities = [
        max(abs(float(value)) for value in sample.get("seat_pin_vel", {}).values())
        for sample in samples
        if sample.get("seat_pin_vel")
    ]
    if pin_velocities:
        out["seat_pin_max_abs_velocity"] = {
            "median": float(median(pin_velocities)),
            "max": float(max(pin_velocities)),
        }
    else:
        out["seat_pin_max_abs_velocity"] = {"median": 0.0, "max": 0.0}
    out["interlock_valid_fraction"] = sum(1 for sample in samples if sample.get("interlock_valid", False)) / len(samples)
    out["grip_valid_fraction"] = sum(1 for sample in samples if sample.get("grip_valid", False)) / len(samples)
    return out


@dataclass(frozen=True)
class ScoreCalibration:
    progress_m: tuple[float, float] = (-0.001, 0.004)
    touch_n: tuple[float, float] = (0.0, 0.20)
    torque_nm: tuple[float, float] = (0.0, 0.08)
    compliance_m: tuple[float, float] = (0.0, 0.004)
    force_n: tuple[float, float] = (0.0, 40.0)
    min_contact_n: float = 0.004
    soft_force_n: float = 40.0
    contact_presence_bonus: float = 0.08


def _norm(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))


def candidate_eligible(aggregate: dict[str, Any], calib: ScoreCalibration = ScoreCalibration()) -> bool:
    contact = float(aggregate.get("nose_total_n", {}).get("median", 0.0))
    force = float(aggregate.get("force_peak_n", {}).get("max", 0.0))
    torque = float(aggregate.get("delta_torque_nm", {}).get("median", 0.0))
    grip = float(aggregate.get("grip_valid_fraction", 0.0))
    return bool(grip > 0.8 and force <= calib.soft_force_n and (contact >= calib.min_contact_n or torque >= 0.004))


def score_candidate(aggregate: dict[str, Any], baseline: dict[str, Any], axis: str | None = None, calib: ScoreCalibration = ScoreCalibration()) -> float:
    if not aggregate or int(aggregate.get("sample_count", 0)) <= 0:
        return -10.0
    progress = aggregate.get("estimated_progress_m", {}).get("median", 0.0) - baseline.get("estimated_progress_m", {}).get("median", 0.0)
    nose = aggregate.get("nose_touch_median_n", {})
    left = float(nose.get("left", 0.0))
    right = float(nose.get("right", 0.0))
    top = float(nose.get("top", 0.0))
    bottom = float(nose.get("bottom", 0.0))
    key = float(nose.get("key", 0.0))
    total = left + right + top + bottom + key
    if total < calib.min_contact_n:
        return -1.0
    if not candidate_eligible(aggregate, calib):
        return -4.0
    lr_contact = left + right
    tb_contact = top + bottom
    lr_sym = 0.0 if lr_contact < calib.min_contact_n else 1.0 - min(1.0, abs(left - right) / max(lr_contact, 1e-6))
    tb_sym = 0.0 if tb_contact < calib.min_contact_n else 1.0 - min(1.0, abs(top - bottom) / max(tb_contact, 1e-6))
    force = aggregate.get("force_peak_n", {}).get("max", 0.0)
    torque = aggregate.get("delta_torque_nm", {}).get("median", 0.0)
    baseline_torque = baseline.get("delta_torque_nm", {}).get("median", torque)
    grip = float(aggregate.get("grip_valid_fraction", 0.0))
    contact_presence_bonus = calib.contact_presence_bonus if total > calib.min_contact_n else 0.0
    signed_bonus = 0.0
    if axis == "Y":
        signed_bonus = -0.06 * abs(float(aggregate.get("signed_lr_touch_n", {}).get("median", 0.0)))
    elif axis == "Z":
        signed_bonus = -0.06 * abs(float(aggregate.get("signed_tb_touch_n", {}).get("median", 0.0)))
    elif axis in {"roll", "pitch", "yaw"}:
        torque_key = {"roll": "delta_torque_x_nm", "pitch": "delta_torque_y_nm", "yaw": "delta_torque_z_nm"}[axis]
        signed_bonus = -0.04 * abs(float(aggregate.get(torque_key, {}).get("median", 0.0)))
    return (
        0.22 * _norm(progress, *calib.progress_m)
        + 0.18 * _norm(total, *calib.touch_n)
        + 0.16 * lr_sym
        + 0.16 * tb_sym
        + 0.10 * _norm(max(0.0, baseline_torque - torque), *calib.torque_nm)
        + 0.18 * grip
        - 0.24 * _norm(force, *calib.force_n)
        + contact_presence_bonus
        + signed_bonus
    )


def strict_probe_reach_report(row: dict[str, Any]) -> dict[str, Any]:
    axis = str(row.get("axis"))
    idx = AXIS_INDEX.get(axis)
    scale = float(row.get("scale", 0.0))
    measured = row.get("measured_stage_qpos", {})
    if idx is None or scale <= 0.0:
        return {"status": "FAIL", "reason": "unknown_axis_or_scale"}
    scale_abs = np.deg2rad(scale) if axis in {"roll", "pitch", "yaw"} else scale
    baseline = measured.get("baseline0_qpos") or measured.get("baseline1_qpos") or row.get("baseline_target")
    negative = measured.get("negative_qpos")
    baseline1 = measured.get("baseline1_qpos")
    positive = measured.get("positive_qpos")
    baseline2 = measured.get("baseline2_qpos")
    if not all(isinstance(v, list) and len(v) >= 6 for v in (baseline, negative, baseline1, positive, baseline2)):
        return {"status": "FAIL", "reason": "missing_measured_qpos"}
    base = np.array(baseline[:6], dtype=float)
    neg = np.array(negative[:6], dtype=float)
    b1 = np.array(baseline1[:6], dtype=float)
    pos = np.array(positive[:6], dtype=float)
    b2 = np.array(baseline2[:6], dtype=float)
    non = [i for i in range(6) if i != idx]
    def _cross_ok(current: np.ndarray, reference: np.ndarray) -> bool:
        for index in non:
            tol = 0.004 if index == 0 else (0.0015 if index in {1, 2} else np.deg2rad(0.35))
            if abs(float(current[index] - reference[index])) > tol:
                return False
        return True

    neg_move = float(neg[idx] - base[idx])
    pos_move = float(pos[idx] - b1[idx])
    neg_ok = -1.2 * scale_abs <= neg_move <= -0.8 * scale_abs
    pos_ok = 0.8 * scale_abs <= pos_move <= 1.2 * scale_abs
    b1_ok = abs(float(b1[idx] - base[idx])) <= 0.10 * scale_abs
    b2_ok = abs(float(b2[idx] - b1[idx])) <= 0.10 * scale_abs
    neg_cross_ok = bool(_cross_ok(neg, base) and _cross_ok(b1, base))
    pos_cross_ok = bool(_cross_ok(pos, b1) and _cross_ok(b2, b1))
    cross_ok = bool(neg_cross_ok and pos_cross_ok)
    selected = str(row.get("selected_direction", "baseline"))
    if selected == "negative":
        ok = bool(neg_ok and b1_ok and neg_cross_ok)
    elif selected == "positive":
        ok = bool(pos_ok and b2_ok and pos_cross_ok)
    else:
        ok = bool(neg_ok and pos_ok and b1_ok and b2_ok and cross_ok)
    return {
        "status": "PASS" if ok else "FAIL",
        "negative_motion": neg_move,
        "positive_motion": pos_move,
        "baseline1_residual": float(b1[idx] - base[idx]),
        "baseline2_residual": float(b2[idx] - b1[idx]),
        "negative_candidate_ok": bool(neg_ok and b1_ok and neg_cross_ok),
        "positive_candidate_ok": bool(pos_ok and b2_ok and pos_cross_ok),
        "crosstalk_ok": cross_ok,
        "reason": None if ok else "strict_reach_condition_failed",
    }
