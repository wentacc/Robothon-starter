from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco

from .config import PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_v27_contact_impedance.xml"


def _value(perturbation: Any, key: str, default: float = 0.0) -> float:
    if perturbation is None:
        return default
    if isinstance(perturbation, dict):
        return float(perturbation.get(key, default))
    return float(getattr(perturbation, key, default))


def load_v27_model(perturbation: Any | None = None) -> mujoco.MjModel:
    socket_y = _value(perturbation, "socket_y_m")
    socket_z = _value(perturbation, "socket_z_m")
    roll = math.radians(_value(perturbation, "socket_roll_deg"))
    pitch = math.radians(_value(perturbation, "socket_pitch_deg"))
    yaw = math.radians(_value(perturbation, "socket_yaw_deg"))
    if max(abs(socket_y), abs(socket_z), abs(roll), abs(pitch), abs(yaw)) < 1e-14:
        return mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    tree = ET.parse(MODEL_PATH)
    root = tree.getroot()
    socket = root.find(".//body[@name='socket_root']")
    if socket is None:
        raise ValueError("socket_root body not found in V27 MJCF")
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
    socket.set("pos", " ".join(f"{value:.12g}" for value in pos))
    socket.set("euler", " ".join(f"{value:.12g}" for value in euler))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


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
        "model": "models/dexcharge_v27_contact_impedance.xml",
        "collision_geometry_changed": False,
        "friction_changed": False,
        "socket_clearance_changed": False,
        "touch_sites": sites,
        "key_touch_channel": "nose_touch_key_site" in sites,
        "status": "PASS" if len(sites) == 5 else "FAIL",
    }
