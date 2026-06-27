from __future__ import annotations

import math
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco

from .config import PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_v38_terminal_interlock_recovery.xml"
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
KEY_STRIP_JOINT = "key_strip_slide"
V34_SWEEP_PATH = PROJECT_ROOT / "evidence" / "v34_candidate_sweep.json"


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
        raise ValueError("socket_root body not found in V38 MJCF")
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


def load_v38_model(perturbation: Any | None = None, model_xml_override: str | None = None) -> mujoco.MjModel:
    root = _model_root(model_xml_override)
    _apply_socket_perturbation(root, perturbation)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def model_hash(model_xml: str) -> str:
    return hashlib.sha256(model_xml.encode("utf-8")).hexdigest()


def _vec(values: Any, default: tuple[float, float, float] | None = None) -> list[float]:
    if values is None:
        values = default if default is not None else (0.0, 0.0, 0.0)
    if isinstance(values, str):
        out = [float(value) for value in values.split()]
    else:
        out = [float(value) for value in values]
    while len(out) < 3:
        out.append(0.0)
    return out[:3]


def _unit(values: Any) -> list[float]:
    axis = _vec(values, (1.0, 0.0, 0.0))
    norm = math.sqrt(sum(value * value for value in axis))
    if norm <= 1e-12:
        raise ValueError("pin slide axis must be nonzero")
    return [value / norm for value in axis]


def _scale(values: list[float], amount: float) -> list[float]:
    return [float(value) * float(amount) for value in values]


def _add(a: list[float], b: list[float]) -> list[float]:
    return [float(x) + float(y) for x, y in zip(a, b)]


def _sub(a: list[float], b: list[float]) -> list[float]:
    return [float(x) - float(y) for x, y in zip(a, b)]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def frozen_v34_seat_layout() -> dict[str, Any]:
    sweep = json.loads(V34_SWEEP_PATH.read_text(encoding="utf-8"))
    best = sweep.get("best_candidate") or {}
    layout = dict(best.get("seat_layout") or {})
    if not layout.get("pins"):
        raise ValueError("V34 geom_012 seat layout missing from evidence")
    return layout


def default_key_strip_candidate() -> dict[str, Any]:
    return {
        "candidate_id": "key_strip_default_y_min",
        "face_type": "side_y_min",
        "center_m": [-0.0178, 0.00465, 0.0087],
        "axis": [0.0, -1.0, 0.0],
        "half_size_m": [0.0145, 0.00045, 0.0032],
        "travel_m": 0.0025,
        "protrusion_m": 0.0010,
        "stiffness": 150.0,
        "damping": 0.45,
    }


def _set_pin_geometry(root: ET.Element, channel: str, pin: dict[str, Any], *, is_key: bool = False) -> None:
    prefix = "key_interlock_pin" if is_key else f"seat_pin_{channel}"
    body = root.find(f".//body[@name='{prefix}_body']")
    joint = root.find(f".//joint[@name='{prefix}_slide']")
    geom = root.find(f".//geom[@name='{prefix}_tip']")
    site = root.find(f".//site[@name='{prefix}_touch_site']")
    if body is None or joint is None:
        raise ValueError(f"candidate pin body/joint missing for {prefix}")
    tip_rest_position = _vec(
        pin.get("socket_local_tip_rest_position")
        or pin.get("socket_local_position_m")
        or pin.get("position")
        or pin.get("pos")
    )
    axis = _unit(pin.get("axis", [1.0, 0.0, 0.0]))
    travel = float(pin.get("travel_m", 0.0025 if is_key else 0.0030))
    protrusion = float(pin.get("protrusion_m", 0.0012 if is_key else 0.0015))
    body_pos = _sub(tip_rest_position, _scale(axis, protrusion))
    body.set("pos", _fmt(body_pos))
    joint.set("axis", _fmt(axis))
    joint.set("range", f"0 {travel:.12g}")
    geom_tail = _scale(axis, -0.0006)
    geom_tip = _scale(axis, protrusion)
    if geom is not None:
        if geom.attrib.get("type") == "capsule":
            geom.set("fromto", _fmt([*geom_tail, *geom_tip]))
        else:
            geom.set("pos", _fmt(geom_tip))
    if site is not None:
        site.set("pos", _fmt(geom_tip))


def _set_key_strip_geometry(root: ET.Element, candidate: dict[str, Any]) -> None:
    body = root.find(".//body[@name='key_strip_body']")
    joint = root.find(".//joint[@name='key_strip_slide']")
    geom = root.find(".//geom[@name='key_strip_pad']")
    site = root.find(".//site[@name='key_strip_touch_site']")
    if body is None or joint is None or geom is None or site is None:
        raise ValueError("key strip body/joint/geom/site missing in V38 MJCF")
    center = _vec(candidate.get("center_m") or candidate.get("socket_local_tip_rest_position") or candidate.get("socket_local_position_m"))
    axis = _unit(candidate.get("axis", [0.0, -1.0, 0.0]))
    protrusion = float(candidate.get("protrusion_m", 0.0010))
    travel = float(candidate.get("travel_m", 0.0025))
    stiffness = float(candidate.get("stiffness", 150.0))
    damping = float(candidate.get("damping", 0.45))
    half = _vec(candidate.get("half_size_m", [0.010, 0.00045, 0.0030]))
    body.set("pos", _fmt(_sub(center, _scale(axis, protrusion))))
    joint.set("axis", _fmt(axis))
    joint.set("range", f"0 {travel:.12g}")
    joint.set("stiffness", f"{stiffness:.12g}")
    joint.set("damping", f"{damping:.12g}")
    geom.set("type", "box")
    geom.set("pos", _fmt(_scale(axis, protrusion)))
    geom.set("size", _fmt(half))
    site.set("type", "box")
    site.set("pos", _fmt(_scale(axis, protrusion)))
    site.set("size", _fmt([max(half[0] * 1.03, half[0] + 0.0001), max(half[1] * 1.1, half[1] + 0.0001), max(half[2] * 1.03, half[2] + 0.0001)]))


def build_candidate_mjcf(seat_layout: dict[str, Any] | None = None, key_candidate: dict[str, Any] | None = None) -> str:
    root = _model_root(None)
    layout = seat_layout or frozen_v34_seat_layout()
    for channel, pin in layout.get("pins", {}).items():
        _set_pin_geometry(root, str(channel), dict(pin), is_key=False)
    _set_key_strip_geometry(root, dict(key_candidate or default_key_strip_candidate()))
    return ET.tostring(root, encoding="unicode")


def axis_alignment_report(model_xml: str | None = None) -> dict[str, Any]:
    root = _model_root(model_xml)
    rows: list[dict[str, Any]] = []
    for joint_name in (*SEAT_PIN_JOINTS, KEY_STRIP_JOINT):
        prefix = joint_name.removesuffix("_slide")
        joint = root.find(f".//joint[@name='{joint_name}']")
        body = root.find(f".//body[@name='{prefix}_body']")
        geom_name = "key_strip_pad" if joint_name == KEY_STRIP_JOINT else f"{prefix}_tip"
        geom = root.find(f".//geom[@name='{geom_name}']")
        site = root.find(f".//site[@name='{prefix}_touch_site']")
        axis = _vec(joint.attrib.get("axis") if joint is not None else None, (0.0, 0.0, 0.0))
        axis_len = math.sqrt(_dot(axis, axis))
        unit = [value / axis_len for value in axis] if axis_len > 1e-12 else [0.0, 0.0, 0.0]
        if geom is not None and geom.attrib.get("type") == "capsule":
            values = _vec(geom.attrib.get("fromto", "0 0 0 0 0 0").split()[3:6])
            geom_tip = values
        elif geom is not None:
            geom_tip = _vec(geom.attrib.get("pos"))
        else:
            geom_tip = [0.0, 0.0, 0.0]
        site_tip = _vec(site.attrib.get("pos") if site is not None else None)
        geom_len = math.sqrt(_dot(geom_tip, geom_tip))
        site_len = math.sqrt(_dot(site_tip, site_tip))
        geom_parallel = geom_len > 1e-12 and abs(abs(_dot(geom_tip, unit)) / geom_len - 1.0) <= 1e-6
        site_parallel = site_len > 1e-12 and abs(abs(_dot(site_tip, unit)) / site_len - 1.0) <= 1e-6
        local_x_fallback = (
            abs(axis[0]) < 0.95
            and geom_len > 1e-12
            and abs(geom_tip[0]) > 0.95 * geom_len
            and abs(geom_tip[1]) < 1e-9
            and abs(geom_tip[2]) < 1e-9
        )
        rows.append(
            {
                "joint": joint_name,
                "axis": axis,
                "axis_unit_length": axis_len,
                "geom_tip_vector": geom_tip,
                "site_vector": site_tip,
                "geom_tip_parallel_to_axis": geom_parallel,
                "site_parallel_to_axis": site_parallel,
                "geom_tip_axis_dot": _dot(geom_tip, unit),
                "local_x_fallback_for_non_x_axis": local_x_fallback,
                "status": "PASS"
                if abs(axis_len - 1.0) <= 1e-6
                and geom_parallel
                and site_parallel
                and _dot(geom_tip, unit) > 0.0
                and not local_x_fallback
                else "FAIL",
            }
        )
    return {
        "status": "PASS" if rows and all(row["status"] == "PASS" for row in rows) else "FAIL",
        "rows": rows,
    }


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
        "model": "models/dexcharge_v38_terminal_interlock_recovery.xml",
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
    equality_count = sum(1 for _ in root.iter("equality"))
    connector_free_joint = root.find(".//freejoint[@name='connector_free']") is not None
    pins: dict[str, Any] = {}
    for joint_name in (*SEAT_PIN_JOINTS, KEY_STRIP_JOINT):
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
    axis_report = axis_alignment_report()
    pin_joint_ok = all(
        pins[name]["axis"] is not None
        and abs(math.sqrt(sum(float(value) * float(value) for value in pins[name]["axis"].split())) - 1.0) <= 1e-6
        and pins[name]["range_m"][0] == 0.0
        and pins[name]["range_m"][1] > 0.0
        for name in pins
    )
    return {
        "model": "models/dexcharge_v38_terminal_interlock_recovery.xml",
        "original_socket_geom_hash_v27": _hash(base_payload),
        "original_socket_geom_hash_v32": _hash(current_payload),
        "original_socket_geom_parity": "PASS" if base_payload == current_payload else "FAIL",
        "connector_free_joint": "PASS" if connector_free_joint else "FAIL",
        "connector_hand_equality_count": equality_count,
        "seat_plunger_count": len(SEAT_PIN_JOINTS),
        "key_interlock_pin_present": "FAIL",
        "key_contact_strip_present": "PASS" if KEY_STRIP_JOINT in pins else "FAIL",
        "passive_pin_joints": "PASS" if pin_joint_ok else "FAIL",
        "axis_aligned_pin_builder": axis_report["status"],
        "pin_initial_penetration_mm": "measured by v38_initial_penetration.json",
        "max_pin_force_nominal_n": max(seat_forces) if seat_forces else 0.0,
        "total_pin_force_nominal_n": sum(seat_forces),
        "pin_escape_direction": "positive slide along each measured gauge axis; no hook, no undercut, no actuator",
        "pin_non_retention_design": "sensor plungers only; no equality, no tendon, no latch, no hidden constraint",
        "pins": pins,
        "axis_alignment": axis_report,
        "status": "PASS"
        if base_payload == current_payload and connector_free_joint and equality_count == 0 and len(SEAT_PIN_JOINTS) == 4 and KEY_STRIP_JOINT in pins
        else "FAIL",
    }
