from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any

import numpy as np

from . import v19_names
from .bridge_episode import BridgeSocketPerturbation, run_bridge_episode
from .v19_insertion_controller import CONTROLLER_SPECS


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def randomized_perturbation(seed: int, config: dict[str, Any]) -> BridgeSocketPerturbation:
    rng = np.random.default_rng(seed)
    pickup = config["pickup_randomization"]
    socket = config["socket_randomization"]
    return BridgeSocketPerturbation(
        seed=seed,
        socket_y_m=float(rng.uniform(*socket["y_m"])),
        socket_z_m=float(rng.uniform(*socket["z_m"])),
        socket_roll_deg=float(rng.uniform(*socket["roll_deg"])),
        socket_pitch_deg=float(rng.uniform(*socket["pitch_deg"])),
        socket_yaw_deg=float(rng.uniform(*socket["yaw_deg"])),
        connector_x_m=float(rng.uniform(*pickup["connector_x_m"])),
        connector_y_m=float(rng.uniform(*pickup["connector_y_m"])),
        connector_yaw_deg=float(rng.uniform(*pickup["connector_yaw_deg"])),
    )


def axis_cases(config: dict[str, Any]) -> list[tuple[str, BridgeSocketPerturbation]]:
    axis = config["axis_cases"]
    yz = float(axis["corner_yz_m"])
    cases = [
        ("nominal_0", BridgeSocketPerturbation(seed=3001)),
        ("nominal_1", BridgeSocketPerturbation(seed=3002)),
        ("nominal_2", BridgeSocketPerturbation(seed=3003)),
        ("y_neg", BridgeSocketPerturbation(seed=4601, socket_y_m=float(axis["y_m"][0]))),
        ("y_pos", BridgeSocketPerturbation(seed=4602, socket_y_m=float(axis["y_m"][1]))),
        ("z_neg", BridgeSocketPerturbation(seed=4603, socket_z_m=float(axis["z_m"][0]))),
        ("z_pos", BridgeSocketPerturbation(seed=4604, socket_z_m=float(axis["z_m"][1]))),
        ("roll_neg", BridgeSocketPerturbation(seed=4605, socket_roll_deg=float(axis["roll_deg"][0]))),
        ("roll_pos", BridgeSocketPerturbation(seed=4606, socket_roll_deg=float(axis["roll_deg"][1]))),
        ("pitch_neg", BridgeSocketPerturbation(seed=4607, socket_pitch_deg=float(axis["pitch_deg"][0]))),
        ("pitch_pos", BridgeSocketPerturbation(seed=4608, socket_pitch_deg=float(axis["pitch_deg"][1]))),
        ("yaw_neg", BridgeSocketPerturbation(seed=4609, socket_yaw_deg=float(axis["yaw_deg"][0]))),
        ("yaw_pos", BridgeSocketPerturbation(seed=4610, socket_yaw_deg=float(axis["yaw_deg"][1]))),
        ("corner_yneg_zneg", BridgeSocketPerturbation(seed=4611, socket_y_m=-yz, socket_z_m=-yz)),
        ("corner_yneg_zpos", BridgeSocketPerturbation(seed=4612, socket_y_m=-yz, socket_z_m=yz)),
        ("corner_ypos_zneg", BridgeSocketPerturbation(seed=4613, socket_y_m=yz, socket_z_m=-yz)),
        ("corner_ypos_zpos", BridgeSocketPerturbation(seed=4614, socket_y_m=yz, socket_z_m=yz)),
    ]
    return cases


def task_stage_summary(row: dict[str, Any], *, latch_enabled: bool = False) -> list[dict[str, Any]]:
    metrics = row["metrics"]
    state_names = set(metrics.get("state_names_seen", []))
    stages = [
        ("SENSOR_SELF_CHECK", metrics.get("finite_state", False), "finite MuJoCo state and expected model sensors"),
        ("FREE_CONNECTOR_PICKUP", metrics.get("grasp_acquired", False), "Phase 2A handoff adapter acquired free connector"),
        ("GRASP_QUALIFICATION", metrics.get("minimum_active_fingers_after_grasp", 0) >= 4, "four fingers including thumb retained after handoff"),
        ("TRANSPORT", metrics.get("minimum_active_fingers_during_preinsert", 0) >= 4 and "PREINSERT_VERIFY" in state_names, "segmented preinsert transit reached"),
        ("CONTACT_ACQUISITION", metrics.get("contact_localize_used", False), "contact-localization state reached with socket approach telemetry"),
        ("TACTILE_MULTI_AXIS_ALIGNMENT", metrics.get("translation_align_used", False) and metrics.get("rotation_align_used", False), "translation and rotation alignment states reached"),
        ("KEYED_INSERTION", row.get("success", False), "evaluator keyed-seat success"),
        ("MECHANICAL_LATCH", False, "not-run because Gate R must pass before latch work"),
        ("EIGHT_NEWTON_PROOF_LOAD", False, "not-run because latch work was not reached"),
        ("CHARGING_HANDSHAKE_CONFIRMATION", False, "not-run because proof-load work was not reached"),
    ]
    return [
        {
            "stage": name,
            "success": bool(success),
            "controller_safe_entry_evidence": evidence,
            "evaluator_physical_evidence": evidence if index < 7 else "not-run",
        }
        for index, (name, success, evidence) in enumerate(stages)
    ]


def run_v19_episode(
    *,
    seed: int,
    controller: str,
    config: dict[str, Any],
    bridge_config: dict[str, Any],
    perturbation: BridgeSocketPerturbation,
    case: str,
    record_telemetry: bool = False,
) -> dict[str, Any]:
    spec = CONTROLLER_SPECS[controller]
    bridge_row = run_bridge_episode(
        seed=seed,
        controller_name=spec.bridge_controller,
        config=bridge_config,
        perturbation=perturbation,
        record_telemetry=record_telemetry,
    )
    metrics = bridge_row["metrics"]
    complete_pre_latch = all(item["success"] for item in task_stage_summary(bridge_row)[:7])
    row = {
        "seed": seed,
        "case": case,
        "controller": controller,
        "bridge_controller": bridge_row["controller"],
        "success": bool(bridge_row["success"]),
        "complete_pre_latch_workflow": bool(complete_pre_latch),
        "complete_ten_stage_workflow": False,
        "failure_reason": bridge_row["failure_reason"],
        "hidden_randomization": perturbation.to_record(),
        "metrics": metrics,
        "state_timeline": bridge_row.get("state_timeline", []),
        "command_stream_hash": bridge_row.get("command_stream_hash"),
        "state_transition_sequence_hash": bridge_row.get("state_transition_sequence_hash"),
        "task_stages": task_stage_summary(bridge_row),
        "telemetry": bridge_row.get("telemetry", []) if record_telemetry else [],
    }
    row["v19_record_hash"] = stable_hash({k: v for k, v in row.items() if k != "telemetry"})
    return row
