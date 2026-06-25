from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v29_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v29_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v29_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v29_probe.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v29_interlock.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v29_observation.py",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _source_scan() -> dict[str, Any]:
    patterns = {
        "runtime_case": re.compile(r"_runtime_case|case[.]startswith|startswith"),
        "legacy_controller_mapping": re.compile(r"HandHeldTactileInsertionController|HandHeldOpenLoopInsertionBaseline|run_bridge_episode"),
        "generic_classifier": re.compile(r"nearest[-_ ]centroid|Euclidean|fit|predict|classifier"),
        "impedance_seat_acceptance": re.compile(r"impedance.*SEAT_CONFIRMED|equilibrium_offset.*SEAT_CONFIRMED"),
        "cached_probe_sequence": re.compile(r"_probe_sequence"),
        "fake_probe": re.compile(r"synthesize_probe_trace|physical_probe_commanded[\"']?\\s*:\\s*False"),
        "evaluator_runtime": re.compile(r"socket_relative_metrics|insertion_depth_m|lateral_error_m|roll_error_deg|pitch_error_deg|yaw_error_deg"),
    }
    hits: list[dict[str, str]] = []
    for path in RUNTIME_FILES:
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _engineering_source_scan() -> dict[str, Any]:
    path = PROJECT_ROOT / "src" / "dexcharge" / "v29_evaluate.py"
    text = path.read_text(encoding="utf-8")
    hits: list[dict[str, str]] = []
    if re.search(r"def _simulate_pin_record[\s\S]*data\.qpos\[adr", text):
        hits.append({"file": path.name, "pattern": "direct_deep_qpos_calibration"})
    if re.search(r"pin_initial_penetration_mm[\"']?\s*:\s*0\.0", (PROJECT_ROOT / "src" / "dexcharge" / "v29_model.py").read_text(encoding="utf-8")):
        hits.append({"file": "v29_model.py", "pattern": "hard_coded_initial_penetration_design_field"})
    episode_text = (PROJECT_ROOT / "src" / "dexcharge" / "v29_episode.py").read_text(encoding="utf-8")
    if re.search(r"stage_x\s*-\s*preinsert_x|preinsert_x\s*=|bridge_preinsert_stage.*estimated_progress", episode_text):
        hits.append({"file": "v29_episode.py", "pattern": "preinsert_referenced_progress"})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _dither_validation() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v29_interlock_dither_triplets.jsonl")
    if not rows:
        return {"status": "FAIL", "rows": 0, "reason": "no interlock dither triplets"}
    equal = True
    unload = True
    for row in rows:
        amps = [float(row.get(key, 0.0)) for key in ("negative_x_dither_m", "baseline_x_dither_m", "positive_x_dither_m")]
        equal = equal and max(amps) - min(amps) <= 1e-5
        unload = unload and bool(row.get("negative_unloaded")) and bool(row.get("baseline_unloaded")) and bool(row.get("positive_unloaded"))
    return {"status": "PASS" if equal and unload else "FAIL", "rows": len(rows), "equal_candidate_dither": equal, "unload": unload}


def _candidate_acceptance() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v29_candidate_acceptance.jsonl")
    commits = [row for row in rows if row.get("commit")]
    rollbacks = [row for row in rows if row.get("rollback")]
    return {"status": "PASS" if rows else "FAIL", "rows": len(rows), "commits": len(commits), "rollbacks": len(rollbacks)}


def validate() -> dict[str, Any]:
    success_plane = _load(EVIDENCE_DIR / "v29_success_plane_cloud.json")
    forensics = _load(EVIDENCE_DIR / "v29_v28_geometry_forensics.json")
    geometry = _load(EVIDENCE_DIR / "v29_seat_pin_geometry.json")
    direction = _load(EVIDENCE_DIR / "v29_pin_direction_validation.json")
    initial_penetration = _load(EVIDENCE_DIR / "v29_initial_penetration.json")
    contact_validation = _load(EVIDENCE_DIR / "v29_contact_audit_validation.json")
    geometry_sweep = _load(EVIDENCE_DIR / "v29_geometry_sweep.json")
    pin_cal = _load(EVIDENCE_DIR / "v29_pin_calibration.json")
    thresholds = _load(EVIDENCE_DIR / "v29_interlock_thresholds.json")
    interlock = _load(EVIDENCE_DIR / "v29_interlock_validation.json")
    non_retention = _load(EVIDENCE_DIR / "v29_pin_non_retention.json")
    nominal = _load(EVIDENCE_DIR / "v29_nominal.json")
    single = _load(EVIDENCE_DIR / "v29_single_axis.json")
    corners = _load(EVIDENCE_DIR / "v29_corners.json")
    axis = _load(EVIDENCE_DIR / "v29_axis.json")
    development = _load(EVIDENCE_DIR / "v29_development.json")
    freeze = _load(EVIDENCE_DIR / "v29_frozen_parameters.json")
    holdout = _load(EVIDENCE_DIR / "v29_holdout.json")
    jam = _load(EVIDENCE_DIR / "v29_jam_recovery.json")
    determinism = _load(EVIDENCE_DIR / "v29_determinism.json")
    audit = _load(EVIDENCE_DIR / "v29_cross_file_audit.json")
    source = _source_scan()
    engineering_source = _engineering_source_scan()
    dither = _dither_validation()
    acceptance = _candidate_acceptance()
    runtime_controller = (PROJECT_ROOT / "src" / "dexcharge" / "v29_controller.py").read_text(encoding="utf-8")
    runtime_corrected_interlock = "PHYSICAL_INTERLOCK_VERIFY" in runtime_controller and "interlock_decision" in runtime_controller and "seat_pin_min_compression" in runtime_controller
    checks = {
        "measured_success_plane": success_plane.get("status") == "PASS" and forensics.get("v28_seat_pin_x_error_mm") is not None,
        "pin_compression_direction": direction.get("status") == "PASS",
        "pin_direction_5": direction.get("correct_direction_count") == 5,
        "pin_unload_5": direction.get("unload_count") == 5,
        "measured_initial_penetration": initial_penetration.get("status") == "PASS",
        "pin_contact_audit": contact_validation.get("status") == "PASS",
        "geometry_sweep": geometry_sweep.get("status") == "PASS",
        "original_socket_geom_parity": geometry.get("original_socket_geom_parity") == "PASS",
        "connector_free_joint": geometry.get("connector_free_joint") == "PASS",
        "no_equality": geometry.get("connector_hand_equality_count") == 0,
        "seat_plunger_count": geometry.get("seat_plunger_count") == 4,
        "key_interlock_pin_present": geometry.get("key_interlock_pin_present") == "PASS",
        "passive_pin_joints": geometry.get("passive_pin_joints") == "PASS",
        "pin_non_retention": non_retention.get("status") == "PASS",
        "interlock_observability": interlock.get("status") == "PASS",
        "interlock_negative_false_positives_zero": interlock.get("negative_false_positives") == 0,
        "positive_compression_floor_nonzero": pin_cal.get("positive_nonzero_contact_floor") == "PASS",
        "nonzero_thresholds": pin_cal.get("nonzero_thresholds") == "PASS",
        "shallow_rejection": interlock.get("shallow_rejection") == "PASS",
        "lateral_rejection": interlock.get("lateral_rejection") == "PASS",
        "roll_rejection": interlock.get("roll_rejection") == "PASS",
        "pitch_rejection": interlock.get("pitch_rejection") == "PASS",
        "yaw_rejection": interlock.get("yaw_rejection") == "PASS",
        "wrong_key_rejection": interlock.get("wrong_key_rejection") == "PASS",
        "runtime_corrected_interlock": runtime_corrected_interlock,
        "no_generic_classifier": not any(hit["pattern"] == "generic_classifier" for hit in source["hits"]),
        "no_impedance_seat_acceptance": not any(hit["pattern"] == "impedance_seat_acceptance" for hit in source["hits"]),
        "no_direct_deep_qpos_calibration": not any(hit["pattern"] == "direct_deep_qpos_calibration" for hit in engineering_source["hits"]),
        "contact_referenced_progress": not any(hit["pattern"] == "preinsert_referenced_progress" for hit in engineering_source["hits"]),
        "no_pin_actuator": geometry.get("passive_pin_joints") == "PASS",
        "dynamic_axis_scheduler": not any(hit["pattern"] == "cached_probe_sequence" for hit in source["hits"]),
        "equal_interlock_dither_validation": dither["status"] == "PASS" if axis else False,
        "candidate_acceptance": acceptance["status"] == "PASS" if axis else False,
        "nominal_3_3_3": nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3,
        "nominal_false_claims_zero": nominal.get("false_seat_claims", 0) == 0 if nominal else False,
        "single_axis_10": single.get("successes") == 10 if single else False,
        "corners_4": corners.get("successes") == 4 if corners else False,
        "axis_17": axis.get("axis_successes") == 17 if axis else False,
        "axis_safety": axis.get("drops", 0) == 0 and axis.get("grip_force_violations", 0) == 0 and axis.get("insertion_force_violations", 0) == 0 if axis else False,
        "axis_determinism": determinism.get("status") == "PASS" if axis else False,
        "axis_cross_file": audit.get("status") == "PASS" if axis else False,
        "development_blocked_until_axis": not development.get("attempts") or axis.get("status") == "PASS",
        "holdout_blocked_until_freeze": not holdout.get("attempts") or freeze.get("status") == "PASS",
        "observation_firewall": firewall_report()["status"] == "PASS",
    }
    gate_ready = all(checks.values()) and development.get("status") == "PASS" and holdout.get("status") == "PASS"
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "source_scan": source,
        "engineering_source_scan": engineering_source,
        "dither_validation": dither,
        "candidate_acceptance": acceptance,
        "metrics": {
            "geometry": geometry,
            "success_plane": success_plane,
            "forensics": forensics,
            "pin_direction": direction,
            "initial_penetration": initial_penetration,
            "contact_audit_validation": contact_validation,
            "geometry_sweep": geometry_sweep,
            "pin_calibration": pin_cal,
            "thresholds": thresholds,
            "interlock": interlock,
            "non_retention": non_retention,
            "nominal": nominal,
            "single_axis": single,
            "corners": corners,
            "axis": axis,
            "development": development,
            "freeze": freeze,
            "holdout": holdout,
            "jam": jam,
        },
        "failure": next((key for key, ok in checks.items() if not ok), None) if not gate_ready else None,
    }
    (EVIDENCE_DIR / "v29_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
