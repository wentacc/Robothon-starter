from __future__ import annotations

from typing import Any

import numpy as np


ROT_AXES = ("roll", "pitch", "yaw")
AXIS_STAGE_INDEX = {"roll": 3, "pitch": 4, "yaw": 5}
AXIS_TORQUE_INDEX = {"roll": 0, "pitch": 1, "yaw": 2}
AXIS_NEG_PHASE = {"roll": "roll_neg", "pitch": "pitch_neg", "yaw": "yaw_neg"}
AXIS_POS_PHASE = {"roll": "roll_pos", "pitch": "pitch_pos", "yaw": "yaw_pos"}


def _median_vector(samples: list[dict[str, Any]], key: str, width: int) -> np.ndarray:
    if not samples:
        return np.zeros(width, dtype=float)
    rows: list[list[float]] = []
    for sample in samples:
        value = list(sample.get(key, []))
        while len(value) < width:
            value.append(0.0)
        rows.append([float(v) for v in value[:width]])
    return np.median(np.asarray(rows, dtype=float), axis=0)


def _median_scalar(samples: list[dict[str, Any]], key: str) -> float:
    if not samples:
        return 0.0
    return float(np.median([float(sample.get(key, 0.0)) for sample in samples]))


def _phase(row: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return list(row.get("samples", {}).get(name, []))


def rotational_impedance_estimate(row: dict[str, Any], axis: str) -> dict[str, Any]:
    if axis not in ROT_AXES:
        raise KeyError(axis)
    baseline = _phase(row, "baseline")
    neg = _phase(row, AXIS_NEG_PHASE[axis])
    pos = _phase(row, AXIS_POS_PHASE[axis])
    if not baseline or not neg or not pos:
        return {"axis": axis, "valid": False, "reason": "missing_phase_samples"}
    stage0 = _median_vector(baseline, "stage_qpos", 6)
    comp0 = _median_vector(baseline, "compliance_qpos", 6)
    torque0 = _median_vector(baseline, "wrist_torque", 3)
    idx = AXIS_STAGE_INDEX[axis]
    tidx = AXIS_TORQUE_INDEX[axis]
    points: list[tuple[float, float]] = []
    transmission_rows: list[dict[str, float]] = []
    for phase_name, samples in ((AXIS_NEG_PHASE[axis], neg), (AXIS_POS_PHASE[axis], pos)):
        stage = _median_vector(samples, "stage_qpos", 6)
        comp = _median_vector(samples, "compliance_qpos", 6)
        torque = _median_vector(samples, "wrist_torque", 3)
        stage_delta = float(stage[idx] - stage0[idx])
        compliance_delta = float(comp[idx] - comp0[idx])
        effective = stage_delta + compliance_delta
        torque_delta = float(torque[tidx] - torque0[tidx])
        points.append((effective, torque_delta))
        command = abs(float(row.get("commanded_excitation_rad", {}).get(axis, 0.0)))
        transmission_rows.append(
            {
                "phase": phase_name,
                "stage_delta_rad": stage_delta,
                "compliance_delta_rad": compliance_delta,
                "effective_delta_rad": effective,
                "transmission_ratio": abs(effective) / command if command > 0.0 else 0.0,
                "torque_delta_nm": torque_delta,
            }
        )
    x = np.asarray([item[0] for item in points], dtype=float)
    y = np.asarray([item[1] for item in points], dtype=float)
    if np.max(np.abs(x)) < 1e-5:
        return {"axis": axis, "valid": False, "reason": "insufficient_effective_motion", "transmission": transmission_rows}
    a = np.vstack([x, np.ones_like(x)]).T
    stiffness, intercept = np.linalg.lstsq(a, y, rcond=None)[0]
    pred = stiffness * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 if ss_tot <= 1e-12 and ss_res <= 1e-12 else 1.0 - ss_res / max(ss_tot, 1e-12)
    equilibrium = float(-intercept / stiffness) if abs(float(stiffness)) > 1e-9 else float("inf")
    force_peak = max(
        float(np.linalg.norm(_median_vector(samples, "wrist_force", 3)))
        for samples in (baseline, neg, pos)
    )
    grip_valid = all(_median_scalar(samples, "grip_valid") >= 0.5 for samples in (baseline, neg, pos))
    min_transmission = min(item["transmission_ratio"] for item in transmission_rows)
    torque_span = float(np.max(y) - np.min(y))
    valid = bool(
        min_transmission >= 0.15
        and torque_span >= 0.002
        and abs(float(stiffness)) >= 0.01
        and r2 >= -0.20
        and force_peak <= 15.0
        and grip_valid
    )
    return {
        "axis": axis,
        "valid": valid,
        "reason": None if valid else "failed_impedance_validity_envelope",
        "stiffness_nm_per_rad": float(stiffness),
        "intercept_nm": float(intercept),
        "equilibrium_offset_rad": equilibrium,
        "equilibrium_offset_deg": float(np.rad2deg(equilibrium)) if np.isfinite(equilibrium) else "inf",
        "fit_quality_r2": float(r2),
        "torque_span_nm": torque_span,
        "force_peak_n": force_peak,
        "grip_valid": grip_valid,
        "transmission": transmission_rows,
    }


def axial_seat_estimate(row: dict[str, Any]) -> dict[str, Any]:
    baseline = _phase(row, "baseline")
    x_neg = _phase(row, "x_neg")
    x_pos = _phase(row, "x_pos")
    if not baseline or not x_neg or not x_pos:
        return {"valid": False, "reason": "missing_axial_samples"}
    stage0 = _median_vector(baseline, "stage_qpos", 6)
    force0 = _median_vector(baseline, "wrist_force", 3)
    rows = []
    for phase_name, samples in (("x_neg", x_neg), ("x_pos", x_pos)):
        stage = _median_vector(samples, "stage_qpos", 6)
        force = _median_vector(samples, "wrist_force", 3)
        dx = float(stage[0] - stage0[0])
        dfx = float(force[0] - force0[0])
        rows.append({"phase": phase_name, "dx_m": dx, "delta_force_x_n": dfx})
    span_x = abs(rows[1]["dx_m"] - rows[0]["dx_m"])
    span_f = abs(rows[1]["delta_force_x_n"] - rows[0]["delta_force_x_n"])
    stiffness = span_f / span_x if span_x > 1e-9 else 0.0
    seat_touch = _median_scalar(baseline, "seat_touch_total")
    valid = bool(span_x >= 0.0005 and stiffness >= 5.0 and seat_touch >= 0.05)
    return {
        "valid": valid,
        "reason": None if valid else "failed_axial_validity_envelope",
        "axial_stiffness_n_per_m": stiffness,
        "motion_span_m": span_x,
        "force_span_n": span_f,
        "seat_touch_total_n": seat_touch,
        "rows": rows,
    }


def impedance_record(row: dict[str, Any]) -> dict[str, Any]:
    rotational = {axis: rotational_impedance_estimate(row, axis) for axis in ROT_AXES}
    axial = axial_seat_estimate(row)
    valid_rot = all(item.get("valid") for item in rotational.values())
    valid = bool(valid_rot and axial.get("valid"))
    return {
        "case": row.get("case"),
        "canonical_evaluator_success": row.get("canonical_evaluator_success"),
        "canonical_label": row.get("canonical_label"),
        "group_id": row.get("group_id"),
        "valid": valid,
        "rotational": rotational,
        "axial": axial,
    }
