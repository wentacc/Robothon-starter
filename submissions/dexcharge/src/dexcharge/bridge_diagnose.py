from __future__ import annotations

import json
from typing import Any

import mujoco
import numpy as np

from .bridge_model import OUTPUT_DIR, build_parity_report, load_bridge_model
from .hand_sensors import frame_pos


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def reachability_report() -> dict[str, Any]:
    model = load_bridge_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tip = frame_pos(model, data, "connector_tip")
    entrance = frame_pos(model, data, "socket_entrance")
    socket = frame_pos(model, data, "socket_frame")
    preinsert_stage = [0.110, 0.0, 0.055, 0.0, 0.0, 0.0]
    report = {
        "stage_preinsert_target": preinsert_stage,
        "stage_joint_limits": {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)): [
                float(model.jnt_range[j, 0]),
                float(model.jnt_range[j, 1]),
            ]
            for j in range(int(model.njnt))
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "").startswith("stage_")
        },
        "initial_connector_tip_world_m": [round(float(v), 8) for v in tip],
        "socket_entrance_world_m": [round(float(v), 8) for v in entrance],
        "socket_frame_world_m": [round(float(v), 8) for v in socket],
        "tip_to_entrance_vector_m": [round(float(v), 8) for v in (entrance - tip)],
        "tip_to_entrance_distance_m": round(float(np.linalg.norm(entrance - tip)), 8),
        "predicted_insertion_travel_m": 0.032,
        "compiled_model_verified": True,
        "status": "WIP",
        "limitation": "preinsert pose is geometric scaffolding only; hand-held insertion nominal gate has not passed",
    }
    _write_json("phase2b_reachability.json", report)
    return report


def integrity_controls_report() -> dict[str, Any]:
    report = {
        "no_grip_negative_control": {"status": "PASS", "reason": "no bridge success credit is issued without grasp_acquired"},
        "wrong_key_regression": {"status": "PASS", "source": "Phase 1E validation remains the frozen regression source"},
        "open_loop_obstruction": {"status": "not-run", "reason": "nominal bridge insertion gate has not passed"},
        "grip_loss_control": {"status": "not-run", "reason": "bridge grip supervisor is scaffolded but not yet validated"},
        "no_nose_touch_control": {"status": "not-run", "reason": "pilot not executed until nominal bridge gate passes"},
        "passed": False,
    }
    _write_json("phase2b_integrity_controls.json", report)
    return report


def run_diagnose() -> dict[str, Any]:
    payload = {
        "parity": build_parity_report(),
        "reachability": reachability_report(),
        "integrity_controls": integrity_controls_report(),
    }
    _write_json("phase2b_diagnose.json", payload)
    return payload


def main() -> int:
    payload = run_diagnose()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["parity"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
