from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


def contact_audit_v32(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    categories = {
        "original_connector_socket": [],
        "connector_seat_pin": [],
        "connector_key_pin": [],
        "other": [],
    }
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or ""
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or ""
        names = {g1, g2}
        has_connector = any(name.startswith("connector_") for name in names)
        has_socket = any(name.startswith("socket_") for name in names)
        has_seat_pin = any(name.startswith("seat_pin_") for name in names)
        has_key_pin = any(name.startswith("key_interlock_pin_") or name.startswith("key_strip_") for name in names)
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, index, force)
        row = {
            "geom1": g1,
            "geom2": g2,
            "point": [float(v) for v in contact.pos],
            "normal": [float(v) for v in contact.frame[:3]],
            "normal_force_n": float(force[0]),
            "dist_m": float(contact.dist),
        }
        if has_connector and has_socket:
            categories["original_connector_socket"].append(row)
        elif has_connector and has_seat_pin:
            categories["connector_seat_pin"].append(row)
        elif has_connector and has_key_pin:
            categories["connector_key_pin"].append(row)
        else:
            categories["other"].append(row)
    summary = {}
    for name, rows in categories.items():
        forces = [abs(float(row["normal_force_n"])) for row in rows]
        summary[name] = {
            "count": len(rows),
            "total_force_n": float(sum(forces)),
            "peak_force_n": float(max(forces) if forces else 0.0),
            "pairs": rows,
        }
    return summary
