from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v33_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v33_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v33_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v33_probe.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v33_interlock.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v33_observation.py",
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
    path = PROJECT_ROOT / "src" / "dexcharge" / "v33_evaluate.py"
    text = path.read_text(encoding="utf-8")
    hits: list[dict[str, str]] = []
    match = re.search(r"def _simulate_pin_record[\s\S]*?\ndef ", text)
    body = match.group(0) if match else ""
    if "data.qpos[adr" in body:
        hits.append({"file": path.name, "pattern": "direct_deep_qpos_calibration"})
    if re.search(r"pin_initial_penetration_mm[\"']?\s*:\s*0\.0", (PROJECT_ROOT / "src" / "dexcharge" / "v33_model.py").read_text(encoding="utf-8")):
        hits.append({"file": "v33_model.py", "pattern": "hard_coded_initial_penetration_design_field"})
    episode_text = (PROJECT_ROOT / "src" / "dexcharge" / "v33_episode.py").read_text(encoding="utf-8")
    if re.search(r"stage_x\s*-\s*preinsert_x|preinsert_x\s*=|bridge_preinsert_stage.*estimated_progress", episode_text):
        hits.append({"file": "v33_episode.py", "pattern": "preinsert_referenced_progress"})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _dither_validation() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v33_interlock_dither_triplets.jsonl")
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
    rows = read_jsonl(OUTPUT_DIR / "v33_candidate_acceptance.jsonl")
    commits = [row for row in rows if row.get("commit")]
    rollbacks = [row for row in rows if row.get("rollback")]
    return {"status": "PASS" if rows else "FAIL", "rows": len(rows), "commits": len(commits), "rollbacks": len(rollbacks)}


def validate() -> dict[str, Any]:
    cloud = _load(EVIDENCE_DIR / "v33_contact_cloud_summary.json")
    v32_forensics = _load(EVIDENCE_DIR / "v33_v32_forensics.json")
    v31_forensics = _load(EVIDENCE_DIR / "v33_v31_forensics.json")
    seat_candidates = _load(EVIDENCE_DIR / "v33_seat_pin_candidates.json")
    key_candidates = _load(EVIDENCE_DIR / "v33_key_pin_candidates.json")
    success_plane = _load(EVIDENCE_DIR / "v33_success_plane_cloud.json")
    forensics = _load(EVIDENCE_DIR / "v33_v28_geometry_forensics.json")
    geometry = _load(EVIDENCE_DIR / "v33_seat_pin_geometry.json")
    direction = _load(EVIDENCE_DIR / "v33_pin_direction_validation.json")
    initial_penetration = _load(EVIDENCE_DIR / "v33_initial_penetration.json")
    contact_validation = _load(EVIDENCE_DIR / "v33_contact_audit_validation.json")
    geometry_sweep = _load(EVIDENCE_DIR / "v33_geometry_sweep.json")
    candidate_sweep = _load(EVIDENCE_DIR / "v33_candidate_sweep.json")
    duration_audit = _load(EVIDENCE_DIR / "v33_candidate_duration_audit.json")
    candidate_recovery = _load(EVIDENCE_DIR / "v33_candidate_positive_recovery.json")
    pin_cal = _load(EVIDENCE_DIR / "v33_pin_calibration.json")
    thresholds = _load(EVIDENCE_DIR / "v33_interlock_thresholds.json")
    interlock = _load(EVIDENCE_DIR / "v33_interlock_validation.json")
    non_retention = _load(EVIDENCE_DIR / "v33_pin_non_retention.json")
    nominal = _load(EVIDENCE_DIR / "v33_nominal.json")
    single = _load(EVIDENCE_DIR / "v33_single_axis.json")
    corners = _load(EVIDENCE_DIR / "v33_corners.json")
    axis = _load(EVIDENCE_DIR / "v33_axis.json")
    development = _load(EVIDENCE_DIR / "v33_development.json")
    freeze = _load(EVIDENCE_DIR / "v33_frozen_parameters.json")
    holdout = _load(EVIDENCE_DIR / "v33_holdout.json")
    jam = _load(EVIDENCE_DIR / "v33_jam_recovery.json")
    determinism = _load(EVIDENCE_DIR / "v33_determinism.json")
    audit = _load(EVIDENCE_DIR / "v33_cross_file_audit.json")
    source = _source_scan()
    engineering_source = _engineering_source_scan()
    dither = _dither_validation()
    acceptance = _candidate_acceptance()
    candidate_rows = read_jsonl(OUTPUT_DIR / "v33_candidate_calibration_raw.jsonl")
    sweep_rows = read_jsonl(OUTPUT_DIR / "v33_geometry_sweep_raw.jsonl")
    calibrated_rows = [row for row in candidate_rows if row.get("model_xml_override_used")]
    hash_changed = bool(calibrated_rows) and all(row.get("model_hash_changed") for row in calibrated_rows) and all(row.get("candidate_model_hash") == row.get("model_hash") for row in calibrated_rows)
    positive_candidate_rows = [row for row in calibrated_rows if row.get("positive_intended")]
    positive_duration_ok = bool(positive_candidate_rows) and all(float(row.get("configured_max_time_s", 0.0) or 0.0) >= 25.0 for row in positive_candidate_rows)
    zero_truth_candidates_marked = all(
        row.get("status") == "FAIL_RUNNER_OR_GEOMETRY_BLOCKED_POSITIVE"
        for row in sweep_rows
        if row.get("uses_real_handheld_data_ctrl_calibration") and int(row.get("positive_truth_count", 0) or 0) == 0
    )
    candidates_with_positive_truth_ge3 = int(geometry_sweep.get("candidates_with_positive_truth_ge3", 0) or 0)
    geometry_stop_rule_valid = (
        geometry_sweep.get("geometry_stop_rule_valid") == "PASS"
        and (
            not geometry_sweep.get("stop_rule_triggered")
            or (int(geometry_sweep.get("handheld_calibrated_candidates", 0) or 0) >= 20 and candidates_with_positive_truth_ge3 >= 10)
        )
    )
    loaded_positive_candidate_exists = any(
        int(row.get("positive_truth_count", 0) or 0) >= 1
        and (
            float(row.get("positive_min_seat_compression", 0.0) or 0.0) > 0.0
            or float(row.get("positive_min_key_compression", 0.0) or 0.0) > 0.0
        )
        for row in sweep_rows
    )
    runtime_controller = (PROJECT_ROOT / "src" / "dexcharge" / "v33_controller.py").read_text(encoding="utf-8")
    runtime_contact_cloud_pins = "PHYSICAL_INTERLOCK_VERIFY" in runtime_controller and "interlock_decision" in runtime_controller and "seat_pin_min_compression" in runtime_controller
    checks = {
        "v32_forensics": v32_forensics.get("status") == "PASS" and v32_forensics.get("invalid_stop_rule") is True,
        "v31_forensics": v31_forensics.get("status") == "PASS" and v31_forensics.get("proof_v31_did_not_run_temporary_candidate_calibration") is True,
        "positive_contact_clouds": int(v31_forensics.get("swept_volume_positive_runs", 0)) >= 31,
        "negative_contact_clouds": int(v31_forensics.get("swept_volume_negative_runs", 0)) >= 66,
        "seat_pin_candidates": int(seat_candidates.get("seat_pin_candidates_evaluated", 0)) >= 80,
        "key_pin_candidates": int(key_candidates.get("key_pin_candidates_evaluated", 0)) >= 40,
        "geometry_candidate_count": int(geometry_sweep.get("geometry_candidates_evaluated", 0)) >= 96,
        "geometry_compile_count": int(geometry_sweep.get("compiled_candidates", 0)) >= 96,
        "real_handheld_candidate_calibration": int(geometry_sweep.get("handheld_calibrated_candidates", 0)) >= 20,
        "candidate_episode_execution": int(geometry_sweep.get("candidate_episodes_run", 0)) >= 220 and len(calibrated_rows) >= 220,
        "candidate_positive_full_duration": duration_audit.get("status") == "PASS" and positive_duration_ok,
        "temporary_model_override": bool(calibrated_rows) and all(row.get("model_xml_override_used") for row in calibrated_rows),
        "candidate_model_hash_changes": hash_changed,
        "zero_truth_candidates_not_used_for_compression_stop": zero_truth_candidates_marked,
        "geometry_stop_rule_valid": geometry_stop_rule_valid,
        "selected_geometry_from_sweep": geometry_sweep.get("selected_geometry_from_real_sweep") == "PASS",
        "measured_success_plane": success_plane.get("status") == "PASS" and forensics.get("v28_seat_pin_x_error_mm") is not None,
        "pin_compression_direction": direction.get("status") == "PASS",
        "pin_direction_handheld": direction.get("handheld_data_ctrl") is True and direction.get("direct_qpos_after_start") is False,
        "pin_direction_5": direction.get("pin_direction_test") == 5,
        "pin_unload_5": direction.get("pin_unload_test") == 5,
        "pin_spring_return_5": direction.get("spring_return_test") == 5,
        "measured_initial_penetration": initial_penetration.get("status") == "PASS",
        "pin_contact_audit": contact_validation.get("status") == "PASS",
        "geometry_sweep": geometry_sweep.get("status") == "PASS",
        "original_socket_geom_parity": geometry.get("original_socket_geom_parity") == "PASS",
        "connector_free_joint": geometry.get("connector_free_joint") == "PASS",
        "no_equality": geometry.get("connector_hand_equality_count") == 0,
        "seat_plunger_count": geometry.get("seat_plunger_count") == 4,
        "key_interlock_pin_present": geometry.get("key_interlock_pin_present") == "PASS",
        "passive_pin_joints": geometry.get("passive_pin_joints") == "PASS",
        "pin_non_retention": non_retention.get("status") == "PASS" or (non_retention.get("status") == "not-run-no-loaded-positive" and not loaded_positive_candidate_exists),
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
        "runtime_contact_cloud_pins": runtime_contact_cloud_pins,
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
            "contact_cloud": cloud,
            "v32_forensics": v32_forensics,
            "v31_forensics": v31_forensics,
            "seat_candidates": seat_candidates,
            "key_candidates": key_candidates,
            "geometry": geometry,
            "success_plane": success_plane,
            "forensics": forensics,
            "pin_direction": direction,
            "initial_penetration": initial_penetration,
            "contact_audit_validation": contact_validation,
            "geometry_sweep": geometry_sweep,
            "candidate_sweep": candidate_sweep,
            "candidate_duration_audit": duration_audit,
            "candidate_positive_recovery": candidate_recovery,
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
    (EVIDENCE_DIR / "v33_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
