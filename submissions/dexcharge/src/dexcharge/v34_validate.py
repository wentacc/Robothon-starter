from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v34_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v34_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v34_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v34_probe.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v34_interlock.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v34_observation.py",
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
    path = PROJECT_ROOT / "src" / "dexcharge" / "v34_evaluate.py"
    text = path.read_text(encoding="utf-8")
    hits: list[dict[str, str]] = []
    match = re.search(r"def _simulate_pin_record[\s\S]*?\ndef ", text)
    body = match.group(0) if match else ""
    if "data.qpos[adr" in body:
        hits.append({"file": path.name, "pattern": "direct_deep_qpos_calibration"})
    if re.search(r"pin_initial_penetration_mm[\"']?\s*:\s*0\.0", (PROJECT_ROOT / "src" / "dexcharge" / "v34_model.py").read_text(encoding="utf-8")):
        hits.append({"file": "v34_model.py", "pattern": "hard_coded_initial_penetration_design_field"})
    episode_text = (PROJECT_ROOT / "src" / "dexcharge" / "v34_episode.py").read_text(encoding="utf-8")
    if re.search(r"stage_x\s*-\s*preinsert_x|preinsert_x\s*=|bridge_preinsert_stage.*estimated_progress", episode_text):
        hits.append({"file": "v34_episode.py", "pattern": "preinsert_referenced_progress"})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _dither_validation() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v34_interlock_dither_triplets.jsonl")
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
    rows = read_jsonl(OUTPUT_DIR / "v34_candidate_acceptance.jsonl")
    commits = [row for row in rows if row.get("commit")]
    rollbacks = [row for row in rows if row.get("rollback")]
    return {"status": "PASS" if rows else "FAIL", "rows": len(rows), "commits": len(commits), "rollbacks": len(rollbacks)}


def validate() -> dict[str, Any]:
    v33_forensics = _load(EVIDENCE_DIR / "v34_v33_forensics.json")
    near_seat = _load(EVIDENCE_DIR / "v34_near_seat_window.json")
    axis_builder = _load(EVIDENCE_DIR / "v34_axis_aligned_pin_builder.json")
    seat_candidates = _load(EVIDENCE_DIR / "v34_near_seat_seat_pin_candidates.json") or _load(EVIDENCE_DIR / "v34_seat_pin_candidates.json")
    key_candidates = _load(EVIDENCE_DIR / "v34_near_seat_key_pin_candidates.json") or _load(EVIDENCE_DIR / "v34_key_pin_candidates.json")
    single_sanity = _load(EVIDENCE_DIR / "v34_single_pin_sanity.json")
    geometry_sweep = _load(EVIDENCE_DIR / "v34_geometry_sweep.json")
    candidate_sweep = _load(EVIDENCE_DIR / "v34_candidate_sweep.json")
    duration_audit = _load(EVIDENCE_DIR / "v34_candidate_duration_audit.json")
    selected_geometry = _load(EVIDENCE_DIR / "v34_selected_pin_geometry.json")
    geometry = _load(EVIDENCE_DIR / "v34_seat_pin_geometry.json")
    direction = _load(EVIDENCE_DIR / "v34_pin_direction_validation.json")
    pin_cal = _load(EVIDENCE_DIR / "v34_pin_calibration.json")
    interlock = _load(EVIDENCE_DIR / "v34_interlock_validation.json")
    non_retention = _load(EVIDENCE_DIR / "v34_pin_non_retention.json")
    nominal = _load(EVIDENCE_DIR / "v34_nominal.json")
    single = _load(EVIDENCE_DIR / "v34_single_axis.json")
    corners = _load(EVIDENCE_DIR / "v34_corners.json")
    axis = _load(EVIDENCE_DIR / "v34_axis.json")
    development = _load(EVIDENCE_DIR / "v34_development.json")
    freeze = _load(EVIDENCE_DIR / "v34_frozen_parameters.json")
    holdout = _load(EVIDENCE_DIR / "v34_holdout.json")
    determinism = _load(EVIDENCE_DIR / "v34_determinism.json")
    audit = _load(EVIDENCE_DIR / "v34_cross_file_audit.json")
    source = _source_scan()
    engineering_source = _engineering_source_scan()
    dither = _dither_validation()
    acceptance = _candidate_acceptance()
    candidate_rows = read_jsonl(OUTPUT_DIR / "v34_candidate_calibration_raw.jsonl")
    sweep_rows = read_jsonl(OUTPUT_DIR / "v34_geometry_sweep_raw.jsonl")
    calibrated_rows = [row for row in candidate_rows if row.get("model_xml_override_used")]
    hash_changed = bool(calibrated_rows) and all(row.get("model_hash_changed") for row in calibrated_rows) and all(row.get("candidate_model_hash") == row.get("model_hash") for row in calibrated_rows)
    positive_candidate_rows = [row for row in calibrated_rows if row.get("positive_intended")]
    positive_duration_ok = bool(positive_candidate_rows) and all(float(row.get("configured_max_time_s", 0.0) or 0.0) >= 25.0 for row in positive_candidate_rows)
    selected = geometry_sweep.get("selected_geometry_from_real_sweep") == "PASS"
    candidates_with_positive_truth_ge3 = int(geometry_sweep.get("candidates_with_positive_truth_ge3", 0) or 0)
    geometry_stop_rule_valid = (
        geometry_sweep.get("geometry_stop_rule_valid") == "PASS"
        and (
            not geometry_sweep.get("stop_rule_triggered")
            or (int(geometry_sweep.get("handheld_calibrated_candidates", 0) or 0) >= 20 and candidates_with_positive_truth_ge3 >= 10)
        )
    )
    checks = {
        "v33_forensics": v33_forensics.get("status") == "PASS" and v33_forensics.get("best_candidate_id") == "geom_013",
        "v33_positive_truth_reproduced": int(v33_forensics.get("best_positive_truth_count", 0) or 0) == 5,
        "v33_upstream_geometry_identified": bool(v33_forensics.get("best_seat_x_mm")) and v33_forensics.get("best_key_x_mm") is not None,
        "near_seat_positive_rows": int(near_seat.get("near_seat_positive_rows", 0) or 0) >= 500,
        "near_seat_negative_rows": int(near_seat.get("near_seat_negative_rows", 0) or 0) > 0,
        "axis_aligned_pin_builder": axis_builder.get("status") == "PASS",
        "geom_tip_axis_alignment": axis_builder.get("status") == "PASS" and all(row.get("geom_tip_parallel_to_axis") and row.get("site_parallel_to_axis") for row in axis_builder.get("rows", [])),
        "seat_layout_candidates": int(seat_candidates.get("seat_pin_candidates_evaluated", 0) or 0) >= 40,
        "key_gauge_candidates": int(key_candidates.get("key_pin_candidates_evaluated", 0) or 0) >= 20,
        "single_pin_sanity_candidates": int(single_sanity.get("single_pin_sanity_candidates", 0) or 0) >= 20,
        "single_pin_direction": int(single_sanity.get("single_pin_direction_test", 0) or 0) == 5,
        "single_pin_unload": int(single_sanity.get("single_pin_unload_test", 0) or 0) == 5,
        "single_pin_spring_return": int(single_sanity.get("single_pin_spring_return", 0) or 0) == 5,
        "candidate_compile_count": int(geometry_sweep.get("compiled_candidates", 0) or 0) >= 20,
        "real_handheld_candidate_calibration": int(geometry_sweep.get("handheld_calibrated_candidates", 0) or 0) >= 20 or selected,
        "candidate_positive_full_duration": (duration_audit.get("status") == "PASS" and positive_duration_ok) or not calibrated_rows,
        "temporary_model_override": (bool(calibrated_rows) and all(row.get("model_xml_override_used") for row in calibrated_rows)) or not calibrated_rows,
        "candidate_model_hash_changes": hash_changed or not calibrated_rows,
        "geometry_stop_rule_valid": geometry_stop_rule_valid,
        "selected_geometry_from_real_sweep": selected,
        "original_socket_geom_parity": geometry.get("original_socket_geom_parity") == "PASS" if selected else True,
        "connector_free_joint": geometry.get("connector_free_joint") == "PASS" if selected else True,
        "no_equality": geometry.get("connector_hand_equality_count") == 0 if selected else True,
        "pin_direction_5": direction.get("pin_direction_test") == 5 if selected else True,
        "pin_unload_5": direction.get("pin_unload_test") == 5 if selected else True,
        "pin_spring_return_5": direction.get("spring_return_test") == 5 if selected else True,
        "pin_non_retention": non_retention.get("status") == "PASS" if selected else True,
        "interlock_observability": interlock.get("status") == "PASS" if selected else True,
        "nonzero_thresholds": pin_cal.get("nonzero_thresholds") == "PASS" if selected else True,
        "runtime_physical_interlock": selected,
        "no_generic_classifier": not any(hit["pattern"] == "generic_classifier" for hit in source["hits"]),
        "no_cached_probe_sequence": not any(hit["pattern"] == "cached_probe_sequence" for hit in source["hits"]),
        "no_direct_deep_qpos_calibration": not any(hit["pattern"] == "direct_deep_qpos_calibration" for hit in engineering_source["hits"]),
        "nominal_3_3_3": nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3 if selected else True,
        "single_axis_10": single.get("successes") == 10 if selected else True,
        "corners_4": corners.get("successes") == 4 if selected else True,
        "axis_17": axis.get("axis_successes") == 17 if selected else True,
        "axis_determinism": determinism.get("status") == "PASS" if selected and axis else True,
        "axis_cross_file": audit.get("status") == "PASS" if selected and axis else True,
        "development_blocked_until_axis": not development.get("attempts") or axis.get("status") == "PASS",
        "holdout_blocked_until_freeze": not holdout.get("attempts") or freeze.get("status") == "PASS",
        "observation_firewall": firewall_report()["status"] == "PASS",
    }
    gate_ready = selected and all(checks.values()) and development.get("status") == "PASS" and holdout.get("status") == "PASS"
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "source_scan": source,
        "engineering_source_scan": engineering_source,
        "dither_validation": dither,
        "candidate_acceptance": acceptance,
        "metrics": {
            "v33_forensics": v33_forensics,
            "near_seat": near_seat,
            "axis_builder": axis_builder,
            "seat_candidates": seat_candidates,
            "key_candidates": key_candidates,
            "single_sanity": single_sanity,
            "geometry_sweep": geometry_sweep,
            "candidate_sweep": candidate_sweep,
            "duration_audit": duration_audit,
            "selected_geometry": selected_geometry,
            "geometry": geometry,
            "pin_direction": direction,
            "pin_calibration": pin_cal,
            "interlock": interlock,
            "non_retention": non_retention,
            "nominal": nominal,
            "single_axis": single,
            "corners": corners,
            "axis": axis,
            "development": development,
            "freeze": freeze,
            "holdout": holdout,
        },
        "failure": next((key for key, ok in checks.items() if not ok), None) if not gate_ready else None,
    }
    (EVIDENCE_DIR / "v34_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload

def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
