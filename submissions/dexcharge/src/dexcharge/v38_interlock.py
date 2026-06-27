from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import mujoco

from .hand_sensors import sensor_values
from . import v38_names


PIN_MAX_M = {
    "upper_left": 0.0030,
    "upper_right": 0.0030,
    "lower_left": 0.0030,
    "lower_right": 0.0030,
    "key": 0.0025,
}


@dataclass(frozen=True)
class InterlockThresholds:
    min_seat_compression: float = 0.55
    max_spread: float = 0.34
    max_left_right_diff: float = 0.30
    max_upper_lower_diff: float = 0.30
    min_key_compression: float = 0.50
    min_key_compression_without_touch: float = 0.033
    min_touch_n: float = 0.002
    max_velocity_mps: float = 0.010

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "InterlockThresholds":
        data = dict(config.get("contact_cloud_pins", {}))
        return cls(
            min_seat_compression=float(data.get("min_seat_compression", cls.min_seat_compression)),
            max_spread=float(data.get("max_spread", cls.max_spread)),
            max_left_right_diff=float(data.get("max_left_right_diff", cls.max_left_right_diff)),
            max_upper_lower_diff=float(data.get("max_upper_lower_diff", cls.max_upper_lower_diff)),
            min_key_compression=float(data.get("min_key_compression", cls.min_key_compression)),
            min_key_compression_without_touch=float(data.get("min_key_compression_without_touch", cls.min_key_compression_without_touch)),
            min_touch_n=float(data.get("min_touch_n", cls.min_touch_n)),
            max_velocity_mps=float(data.get("max_velocity_mps", cls.max_velocity_mps)),
        )


def _sensor(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    try:
        return float(sensor_values(model, data, name)[0])
    except KeyError:
        return 0.0


def pin_sensor_sample(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, dict[str, float]]:
    pos: dict[str, float] = {}
    vel: dict[str, float] = {}
    touch: dict[str, float] = {}
    for channel in v38_names.SEAT_PIN_CHANNELS:
        base = f"seat_pin_{channel}"
        pos[channel] = _sensor(model, data, f"{base}_pos")
        vel[channel] = _sensor(model, data, f"{base}_vel")
        touch[channel] = _sensor(model, data, f"{base}_touch")
    pos["key"] = _sensor(model, data, "key_strip_pos")
    vel["key"] = _sensor(model, data, "key_strip_vel")
    touch["key"] = _sensor(model, data, "key_strip_touch")
    return {"pos": pos, "vel": vel, "touch": touch}


def normalized_compression(pos: Mapping[str, float]) -> dict[str, float]:
    return {
        channel: max(0.0, min(1.0, float(value) / PIN_MAX_M[channel]))
        for channel, value in pos.items()
        if channel in PIN_MAX_M
    }


def interlock_features(pin_sample: Mapping[str, Mapping[str, float]]) -> dict[str, float | int | dict[str, float]]:
    pos = pin_sample.get("pos", {})
    vel = pin_sample.get("vel", {})
    touch = pin_sample.get("touch", {})
    comp = normalized_compression(pos)
    seat = {channel: float(comp.get(channel, 0.0)) for channel in v38_names.SEAT_PIN_CHANNELS}
    left_avg = 0.5 * (seat["upper_left"] + seat["lower_left"])
    right_avg = 0.5 * (seat["upper_right"] + seat["lower_right"])
    upper_avg = 0.5 * (seat["upper_left"] + seat["upper_right"])
    lower_avg = 0.5 * (seat["lower_left"] + seat["lower_right"])
    values = list(seat.values())
    key_compression = float(comp.get("key", 0.0))
    key_touch = float(touch.get("key", 0.0))
    key_signal = max(key_compression, key_touch)
    return {
        "compression": comp,
        "min_seat_compression": min(values),
        "seat_compression_spread": max(values) - min(values),
        "left_right_diff": left_avg - right_avg,
        "upper_lower_diff": upper_avg - lower_avg,
        "key_compression": key_compression,
        "key_touch_n": key_touch,
        "key_interlock_margin": key_signal,
        "active_touch_regions": sum(1 for channel in v38_names.SEAT_PIN_CHANNELS if float(touch.get(channel, 0.0)) > 0.0),
        "max_abs_pin_velocity": max(abs(float(v)) for v in vel.values()) if vel else 0.0,
        "total_pin_touch_n": sum(float(v) for v in touch.values()),
    }


def interlock_decision(
    pin_sample: Mapping[str, Mapping[str, float]],
    config: Mapping[str, Any],
    *,
    grip_valid: bool = True,
    force_safe: bool = True,
) -> dict[str, Any]:
    return combined_interlock_decision(
        pin_sample,
        depth_estimate_m=None,
        grip_valid=grip_valid,
        force_safe=force_safe,
        config=config,
    )


def combined_interlock_decision(
    pin_sample: Mapping[str, Mapping[str, float]],
    depth_estimate_m: float | None,
    grip_valid: bool,
    force_safe: bool,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    thresholds = InterlockThresholds.from_config(config)
    features = interlock_features(pin_sample)
    comp = features["compression"]
    touch = pin_sample.get("touch", {})
    seat_cfg = config.get("seat_monitor", {})
    depth_threshold = float(seat_cfg.get("estimated_progress_threshold_m", 0.030))
    depth_valid = True if depth_estimate_m is None else float(depth_estimate_m) >= depth_threshold
    seat_values = {channel: float(comp.get(channel, 0.0)) for channel in v38_names.SEAT_PIN_CHANNELS}
    left_avg = 0.5 * (seat_values["upper_left"] + seat_values["lower_left"])
    right_avg = 0.5 * (seat_values["upper_right"] + seat_values["lower_right"])
    upper_avg = 0.5 * (seat_values["upper_left"] + seat_values["upper_right"])
    lower_avg = 0.5 * (seat_values["lower_left"] + seat_values["lower_right"])
    diagonal = (seat_values["upper_left"] + seat_values["lower_right"]) - (seat_values["upper_right"] + seat_values["lower_left"])
    key_touch = float(features["key_touch_n"])
    key_compression = float(features["key_compression"])
    key_valid = bool(
        key_touch >= thresholds.min_key_compression
        or key_compression >= thresholds.min_key_compression_without_touch
    )
    key_margin = max(
        key_touch - thresholds.min_key_compression,
        key_compression - thresholds.min_key_compression_without_touch,
    )
    missing = {channel: thresholds.min_seat_compression - value for channel, value in seat_values.items()}
    residuals = {
        "min_seat_margin": float(features["min_seat_compression"]) - thresholds.min_seat_compression,
        "key_margin": key_margin,
        "key_touch_margin": key_touch - thresholds.min_key_compression,
        "key_compression_without_touch_margin": key_compression - thresholds.min_key_compression_without_touch,
        "spread_margin": thresholds.max_spread - float(features["seat_compression_spread"]),
        "left_right_balance_margin": thresholds.max_left_right_diff - abs(float(features["left_right_diff"])),
        "upper_lower_balance_margin": thresholds.max_upper_lower_diff - abs(float(features["upper_lower_diff"])),
        "missing_upper_left": missing["upper_left"],
        "missing_upper_right": missing["upper_right"],
        "missing_lower_left": missing["lower_left"],
        "missing_lower_right": missing["lower_right"],
        "left_right_diff": left_avg - right_avg,
        "upper_lower_diff": upper_avg - lower_avg,
        "diagonal_diff": diagonal,
        "depth_margin_m": (float(depth_estimate_m) - depth_threshold) if depth_estimate_m is not None else 0.0,
    }
    predicates = {
        "four_seat_valid": all(float(comp.get(channel, 0.0)) >= thresholds.min_seat_compression for channel in v38_names.SEAT_PIN_CHANNELS),
        "all_four_seat_pins_compressed": all(float(comp.get(channel, 0.0)) >= thresholds.min_seat_compression for channel in v38_names.SEAT_PIN_CHANNELS),
        "minimum_compression": float(features["min_seat_compression"]) >= thresholds.min_seat_compression,
        "compression_spread": float(features["seat_compression_spread"]) <= thresholds.max_spread,
        "left_right_balance": abs(float(features["left_right_diff"])) <= thresholds.max_left_right_diff,
        "upper_lower_balance": abs(float(features["upper_lower_diff"])) <= thresholds.max_upper_lower_diff,
        "key_valid": key_valid,
        "key_interlock": key_valid,
        "key_touch_or_strong_compression": key_valid,
        "depth_valid": depth_valid,
        "touch_persistence": all(
            max(float(comp.get(channel, 0.0)), float(touch.get(channel, 0.0))) >= thresholds.min_touch_n
            for channel in v38_names.PIN_CHANNELS
        ),
        "pin_velocity_low": float(features["max_abs_pin_velocity"]) <= thresholds.max_velocity_mps,
        "grip_valid": bool(grip_valid),
        "force_safe": bool(force_safe),
    }
    return {
        "status": "PASS" if all(predicates.values()) else "FAIL",
        "valid": bool(all(predicates.values())),
        "four_seat_valid": bool(predicates["four_seat_valid"] and predicates["minimum_compression"] and predicates["compression_spread"] and predicates["left_right_balance"] and predicates["upper_lower_balance"]),
        "key_valid": bool(predicates["key_valid"]),
        "depth_valid": bool(depth_valid),
        "velocity_low": bool(predicates["pin_velocity_low"]),
        "residuals": residuals,
        "predicates": predicates,
        "features": features,
        "thresholds": thresholds.__dict__,
    }
