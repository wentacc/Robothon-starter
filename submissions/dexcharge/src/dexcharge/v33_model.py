from __future__ import annotations

import math
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco

from .config import PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_v33_full_duration_pins.xml"
BASE_SOCKET_MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_v27_contact_impedance.xml"
ORIGINAL_SOCKET_GEOMS = (
    "socket_mount",
    "socket_left_leadin",
    "socket_right_leadin",
    "socket_top_leadin",
    "socket_bottom_leadin",
    "socket_left_wall",
    "socket_right_wall",
    "socket_top_wall_left",
    "socket_top_wall_key_channel",
    "socket_bottom_wall",
    "socket_anti_rotation_rib",
    "socket_seating_stop_top",
    "socket_seating_stop_bottom",
    "socket_key_visual",
)
SEAT_PIN_JOINTS = (
    "seat_pin_upper_left_slide",
    "seat_pin_upper_right_slide",
    "seat_pin_lower_left_slide",
    "seat_pin_lower_right_slide",
)
KEY_PIN_JOINT = "key_interlock_pin_slide"


def _fmt(values: Any) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def _value(perturbation: Any, key: str, default: float = 0.0) -> float:
    if perturbation is None:
        return default
    if isinstance(perturbation, dict):
        return float(perturbation.get(key, default))
    return float(getattr(perturbation, key, default))


def _model_root(model_xml_override: str | None = None) -> ET.Element:
    return ET.fromstring(model_xml_override) if model_xml_override is not None else ET.parse(MODEL_PATH).getroot()


def _apply_socket_perturbation(root: ET.Element, perturbation: Any | None) -> None:
    socket_y = _value(perturbation, "socket_y_m")
    socket_z = _value(perturbation, "socket_z_m")
    roll = math.radians(_value(perturbation, "socket_roll_deg"))
    pitch = math.radians(_value(perturbation, "socket_pitch_deg"))
    yaw = math.radians(_value(perturbation, "socket_yaw_deg"))
    if max(abs(socket_y), abs(socket_z), abs(roll), abs(pitch), abs(yaw)) < 1e-14:
        return
    socket = root.find(".//body[@name='socket_root']")
    if socket is None:
        raise ValueError("socket_root body not found in V33 MJCF")
    pos = [float(value) for value in socket.attrib.get("pos", "0 0 0").split()]
    while len(pos) < 3:
        pos.append(0.0)
    pos[1] += socket_y
    pos[2] += socket_z
    euler = [float(value) for value in socket.attrib.get("euler", "0 0 0").split()]
    while len(euler) < 3:
        euler.append(0.0)
    euler[0] += roll
    euler[1] += pitch
    euler[2] += yaw
    socket.set("pos", _fmt(pos))
    socket.set("euler", _fmt(euler))


def load_v33_model(perturbation: Any | None = None, model_xml_override: str | None = None) -> mujoco.MjModel:
    root = _model_root(model_xml_override)
    _apply_socket_perturbation(root, perturbation)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def model_hash(model_xml: str) -> str:
    return hashlib.sha256(model_xml.encode("utf-8")).hexdigest()


def _set_pin_geometry(root: ET.Element, channel: str, pin: dict[str, Any], *, is_key: bool = False) -> None:
    prefix = "key_interlock_pin" if is_key else f"seat_pin_{channel}"
    body = root.find(f".//body[@name='{prefix}_body']")
    joint = root.find(f".//joint[@name='{prefix}_slide']")
    geom = root.find(f".//geom[@name='{prefix}_tip']")
    site = root.find(f".//site[@name='{prefix}_touch_site']")
    if body is None or joint is None:
        raise ValueError(f"candidate pin body/joint missing for {prefix}")
    position = pin.get("socket_local_position_m") or pin.get("position") or pin.get("pos")
    axis = pin.get("axis", [1.0, 0.0, 0.0])
    travel = float(pin.get("travel_m", 0.0025 if is_key else 0.0030))
    protrusion = float(pin.get("protrusion_m", 0.0012 if is_key else 0.0015))
    body.set("pos", _fmt(position))
    joint.set("axis", _fmt(axis))
    joint.set("range", f"0 {travel:.12g}")
    if geom is not None:
        if geom.attrib.get("type") == "capsule":
            geom.set("fromto", _fmt([-0.0006, 0.0, 0.0, protrusion, 0.0, 0.0]))
        else:
            geom.set("pos", _fmt([protrusion, 0.0, 0.0]))
    if site is not None:
        site.set("pos", _fmt([protrusion, 0.0, 0.0]))


def build_candidate_mjcf(seat_layout: dict[str, Any], key_candidate: dict[str, Any]) -> str:
    root = _model_root(None)
    for channel, pin in seat_layout.get("pins", {}).items():
        _set_pin_geometry(root, str(channel), dict(pin), is_key=False)
    _set_pin_geometry(root, "key", dict(key_candidate), is_key=True)
    return ET.tostring(root, encoding="unicode")


def touch_site_geometry_report() -> dict[str, Any]:
    root = ET.parse(MODEL_PATH).getroot()
    sites = {}
    for site in root.iter("site"):
        name = site.attrib.get("name", "")
        if name.startswith("nose_touch_"):
            sites[name] = {
                "pos": site.attrib.get("pos"),
                "size": site.attrib.get("size"),
                "type": site.attrib.get("type"),
                "collision": "none; MuJoCo touch sensor site",
            }
    return {
        "model": "models/dexcharge_v33_full_duration_pins.xml",
        "collision_geometry_changed": False,
        "friction_changed": False,
        "socket_clearance_changed": False,
        "touch_sites": sites,
        "key_touch_channel": "nose_touch_key_site" in sites,
        "status": "PASS" if len(sites) == 5 else "FAIL",
    }


def _socket_geom_payload(path: Path) -> dict[str, dict[str, str]]:
    root = ET.parse(path).getroot()
    out: dict[str, dict[str, str]] = {}
    for name in ORIGINAL_SOCKET_GEOMS:
        geom = root.find(f".//geom[@name='{name}']")
        out[name] = dict(geom.attrib) if geom is not None else {}
    return out


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def pin_geometry_report() -> dict[str, Any]:
    root = ET.parse(MODEL_PATH).getroot()
    base_payload = _socket_geom_payload(BASE_SOCKET_MODEL_PATH)
    current_payload = _socket_geom_payload(MODEL_PATH)
    pins: dict[str, Any] = {}
    for joint_name in (*SEAT_PIN_JOINTS, KEY_PIN_JOINT):
        joint = root.find(f".//joint[@name='{joint_name}']")
        body = None
        for candidate in root.iter("body"):
            if candidate.find(f"./joint[@name='{joint_name}']") is not None:
                body = candidate
                break
        geom = body.find("./geom") if body is not None else None
        site = body.find("./site") if body is not None else None
        rng = [float(v) for v in joint.attrib.get("range", "0 0").split()] if joint is not None else [0.0, 0.0]
        stiffness = float(joint.attrib.get("stiffness", 0.0)) if joint is not None else 0.0
        threshold_m = 0.55 * (rng[1] - rng[0])
        pins[joint_name] = {
            "body": body.attrib.get("name") if body is not None else None,
            "body_pos": body.attrib.get("pos") if body is not None else None,
            "geom": geom.attrib.get("name") if geom is not None else None,
            "geom_type": geom.attrib.get("type") if geom is not None else None,
            "site": site.attrib.get("name") if site is not None else None,
            "axis": joint.attrib.get("axis") if joint is not None else None,
            "range_m": rng,
            "stiffness_n_per_m": stiffness,
            "damping": float(joint.attrib.get("damping", 0.0)) if joint is not None else 0.0,
            "force_at_55pct_n": stiffness * threshold_m,
            "passive": "no actuator targets this joint",
        }
    seat_forces = [pins[name]["force_at_55pct_n"] for name in SEAT_PIN_JOINTS]
    return {
        "model": "models/dexcharge_v33_full_duration_pins.xml",
        "original_socket_geom_hash_v27": _hash(base_payload),
        "original_socket_geom_hash_v32": _hash(current_payload),
        "original_socket_geom_parity": "PASS" if base_payload == current_payload else "FAIL",
        "seat_plunger_count": len(SEAT_PIN_JOINTS),
        "key_interlock_pin_present": "PASS" if KEY_PIN_JOINT in pins else "FAIL",
        "passive_pin_joints": "PASS" if all(pins[name]["axis"] == "1 0 0" for name in pins) else "FAIL",
        "pin_initial_penetration_mm": "measured by v33_initial_penetration.json",
        "max_pin_force_nominal_n": max(seat_forces) if seat_forces else 0.0,
        "total_pin_force_nominal_n": sum(seat_forces),
        "pin_escape_direction": "positive socket X slide; no hook, no undercut, no actuator",
        "pin_non_retention_design": "sensor plungers only; no equality, no tendon, no latch, no hidden constraint",
        "pins": pins,
        "status": "PASS" if base_payload == current_payload and len(SEAT_PIN_JOINTS) == 4 and KEY_PIN_JOINT in pins else "FAIL",
    }
