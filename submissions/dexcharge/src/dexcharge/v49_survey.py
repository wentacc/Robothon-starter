from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _finite_points(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, y in points:
        xf = float(x)
        yf = float(y)
        if np.isfinite(xf) and np.isfinite(yf):
            out.append((xf, yf))
    return out


def fit_parabolic_center(points: list[tuple[float, float]]) -> dict:
    finite = _finite_points(points)
    if len(finite) < 3:
        return {
            "valid": False,
            "center_offset": 0.0,
            "curvature": 0.0,
            "fit_quality": 0.0,
            "peak_x": 0.0,
            "residuals": [],
            "reason": "insufficient_points",
        }
    finite.sort(key=lambda item: item[0])
    offsets = np.array([item[0] for item in finite], dtype=float)
    stops = np.array([item[1] for item in finite], dtype=float)
    peak_index = int(np.argmax(stops))
    lo = max(0, peak_index - 2)
    hi = min(len(finite), peak_index + 3)
    if hi - lo < 3:
        lo = max(0, min(lo, len(finite) - 3))
        hi = min(len(finite), lo + 3)
    fit_offsets = offsets[lo:hi]
    fit_stops = stops[lo:hi]
    try:
        a, b, c = np.polyfit(fit_offsets, fit_stops, deg=2)
    except np.linalg.LinAlgError:
        return {
            "valid": False,
            "center_offset": float(offsets[peak_index]),
            "curvature": 0.0,
            "fit_quality": 0.0,
            "peak_x": float(stops[peak_index]),
            "residuals": [],
            "reason": "singular_fit",
        }
    predicted = a * fit_offsets * fit_offsets + b * fit_offsets + c
    residuals = fit_stops - predicted
    ss_res = float(np.sum(residuals * residuals))
    ss_tot = float(np.sum((fit_stops - float(np.mean(fit_stops))) ** 2))
    quality = 1.0 if ss_tot <= 1e-12 and ss_res <= 1e-12 else max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))
    if abs(float(a)) <= 1e-12:
        center = float(offsets[peak_index])
        reason = "flat_fit"
        valid = False
    else:
        center = float(-b / (2.0 * a))
        reason = "ok"
        span_ok = float(np.min(offsets)) <= center <= float(np.max(offsets))
        valid = bool(a < 0.0 and span_ok and np.isfinite(center))
    peak_x = float(a * center * center + b * center + c) if valid else float(stops[peak_index])
    return {
        "valid": bool(valid),
        "center_offset": center,
        "curvature": float(a),
        "fit_quality": float(quality),
        "peak_x": peak_x,
        "residuals": [float(v) for v in residuals],
        "fit_points": [(float(x), float(y)) for x, y in zip(fit_offsets, fit_stops)],
        "reason": reason,
    }


def fit_axis_from_two_depth_centers(center1, center2, dx) -> dict:
    dx_f = float(dx)
    if abs(dx_f) <= 1e-9:
        return {
            "valid": False,
            "yaw_estimate_rad": 0.0,
            "pitch_estimate_rad": 0.0,
            "fit_quality": 0.0,
            "reason": "zero_dx",
        }
    y1, z1 = float(center1[0]), float(center1[1])
    y2, z2 = float(center2[0]), float(center2[1])
    yaw = float(np.arctan2(y2 - y1, dx_f))
    pitch = float(np.arctan2(z2 - z1, dx_f))
    finite = all(np.isfinite(v) for v in (y1, z1, y2, z2, yaw, pitch))
    angle_ok = abs(yaw) <= np.deg2rad(8.0) and abs(pitch) <= np.deg2rad(6.0)
    return {
        "valid": bool(finite and angle_ok),
        "yaw_estimate_rad": yaw if finite else 0.0,
        "pitch_estimate_rad": pitch if finite else 0.0,
        "fit_quality": 1.0 if finite and angle_ok else 0.0,
        "reason": "ok" if finite and angle_ok else "angle_or_finite_check_failed",
    }


def combine_pose_estimates(peck_fit, two_depth_fit) -> dict:
    y0 = float(peck_fit.get("y_center", 0.0))
    z0 = float(peck_fit.get("z_center", 0.0))
    yq = float(peck_fit.get("y_quality", 0.0))
    zq = float(peck_fit.get("z_quality", 0.0))
    two_valid = bool(two_depth_fit.get("valid", False))
    two_q = float(two_depth_fit.get("fit_quality", 0.0)) if two_valid else 0.0
    yaw = float(two_depth_fit.get("yaw_estimate_rad", 0.0)) if two_valid else 0.0
    pitch = float(two_depth_fit.get("pitch_estimate_rad", 0.0)) if two_valid else 0.0
    return {
        "valid": bool(peck_fit.get("valid", False)),
        "y0_m": y0,
        "z0_m": z0,
        "yaw_rad": yaw,
        "pitch_rad": pitch,
        "yaw_confidence": two_q,
        "pitch_confidence": two_q,
        "center_confidence": min(yq, zq),
        "two_depth_used": two_valid,
    }
