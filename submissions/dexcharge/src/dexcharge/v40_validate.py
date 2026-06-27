from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v40_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v40_interlock.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v40_observation.py",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _source_scan() -> dict[str, Any]:
    patterns = {
        "runtime_case": re.compile(r"_runtime_case|case[.]startswith"),
        "evaluator_runtime": re.compile(r"socket_relative_metrics|insertion_depth_m|lateral_error_m|roll_error_deg|pitch_error_deg|yaw_error_deg"),
        "generic_classifier": re.compile(r"nearest[-_ ]centroid|classifier|predict\("),
        "cached_probe_sequence": re.compile(r"_probe_sequence"),
        "key_point_plunger_runtime": re.compile(r"key_interlock_pin_slide|key_interlock_pin_touch"),
        "seat_confirm_without_interlock": re.compile(r"SEAT_CONFIRMED"),
    }
    hits: list[dict[str, str]] = []
    for path in RUNTIME_FILES:
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if name == "seat_confirm_without_interlock":
                if path.name == "v40_controller.py" and "combined_interlock_decision_valid" in text and "combined_interlock_decision(" in text:
                    continue
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def validate() -> dict[str, Any]:
    forensics = _load(EVIDENCE_DIR / "v40_v39_forensics.json")
    geometry = _load(EVIDENCE_DIR / "v40_frozen_seat_pin_geometry.json") or _load(EVIDENCE_DIR / "v40_selected_interlock_geometry.json")
    four = _load(EVIDENCE_DIR / "v40_four_seat_interlock_validation.json") or _load(EVIDENCE_DIR / "v36_four_seat_interlock_validation.json")
    key_candidates = _load(EVIDENCE_DIR / "v40_key_strip_candidates.json") or _load(EVIDENCE_DIR / "v36_key_strip_candidates.json")
    key = _load(EVIDENCE_DIR / "v40_key_strip_validation.json") or _load(EVIDENCE_DIR / "v36_key_strip_validation.json")
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    axis = _load(EVIDENCE_DIR / "v40_axis.json")
    equal_dither = _load(EVIDENCE_DIR / "v40_equal_interlock_dither.json")
    scale_audit = _load(EVIDENCE_DIR / "v40_scale_audit.json")
    recovery_timing = _load(EVIDENCE_DIR / "v40_recovery_timing.json")
    terminal_score = _load(EVIDENCE_DIR / "v40_terminal_interlock_score.json")
    progressive_x = _load(EVIDENCE_DIR / "v40_progressive_x_advance.json")
    terminal_regrip = _load(EVIDENCE_DIR / "v40_terminal_regrip.json")
    development = _load(EVIDENCE_DIR / "v40_development.json")
    freeze = _load(EVIDENCE_DIR / "v40_frozen_parameters.json")
    holdout = _load(EVIDENCE_DIR / "v40_holdout.json")
    four_rows = read_jsonl(OUTPUT_DIR / "v40_four_seat_calibration_raw.jsonl") or read_jsonl(OUTPUT_DIR / "v36_four_seat_calibration_raw.jsonl")
    key_rows = read_jsonl(OUTPUT_DIR / "v40_key_strip_calibration_raw.jsonl") or read_jsonl(OUTPUT_DIR / "v36_key_strip_calibration_raw.jsonl")
    x_rows = read_jsonl(OUTPUT_DIR / "v40_x_reseat_cycles.jsonl")
    progressive_rows = read_jsonl(OUTPUT_DIR / "v40_progressive_x_advance.jsonl")
    regrip_rows = read_jsonl(OUTPUT_DIR / "v40_terminal_regrip_events.jsonl")
    score_rows = read_jsonl(OUTPUT_DIR / "v40_terminal_candidate_scores.jsonl")
    source = _source_scan()
    key_calibrated = int(key.get("key_strip_calibrated_candidates", 0) or 0)
    combined_fp = int(key.get("combined_negative_false_positives", 999) or 0) if key else 999
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    interlock_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_interlock.py").read_text(encoding="utf-8")
    checks = {
        "v39_forensics": forensics.get("status") == "PASS" and int(forensics.get("x_reseat_rejected_for_grip_false", -1)) > 0,
        "seat_pins_frozen": geometry.get("seat_pins_frozen_from_v34") == "PASS",
        "original_socket_geom_parity": geometry.get("original_socket_geom_parity") == "PASS",
        "connector_free_joint": geometry.get("connector_free_joint") == "PASS",
        "no_connector_hand_equality": int(geometry.get("connector_hand_equality_count", 0) or 0) == 0,
        "initial_penetration": float(geometry.get("pin_initial_penetration_mm", 999.0)) <= 1e-6,
        "four_seat_full_calibration": len(four_rows) >= 50 and int(four.get("positive_total", 0) or 0) >= 20,
        "four_seat_rule": four.get("status") == "PASS",
        "key_strip_candidate_count": int((key_candidates or _load(EVIDENCE_DIR / "v36_key_strip_candidates.json")).get("key_strip_candidates", 0) or 0) == 48,
        "key_strip_full_calibration": key_calibrated == 48 and len(key_rows) >= 48 * 11,
        "combined_evaluated": "combined_negative_false_positives" in key and "combined_positive_tp" in key,
        "selected_from_combined": not key.get("selected") or key.get("selected", {}).get("combined_negative_false_positives") == 0,
        "combined_interlock": combined.get("status") == "PASS",
        "runtime_interlock_function_unified": "combined_interlock_decision(" in controller_text and "def combined_interlock_decision" in interlock_text,
        "seat_confirmation_requires_interlock": "combined_interlock_decision_valid" in controller_text and "contact_cloud_pins_valid" in controller_text,
        "physical_interlock_timeout_recovery": "TERMINAL_INTERLOCK_RECOVERY_UNLOAD" in controller_text and "physical_interlock_timeout_start_terminal_recovery" in controller_text,
        "progressive_x_advance_mode": "TERMINAL_REGRIP_SETTLE" in controller_text and "progressive_x_advance" in controller_text,
        "terminal_regrip": terminal_regrip.get("status") == "PASS" and (len(regrip_rows) > 0 or all(row.get("grip_after") for row in progressive_rows)) if axis else False,
        "progressive_x_cycles_nonzero": int(axis.get("progressive_x_advance_cycles", 0) or 0) > 0 and len(progressive_rows) > 0 if axis else False,
        "progressive_x_cumulative_motion": float(axis.get("max_cumulative_achieved_x_m", 0.0) or 0.0) >= 0.0015 if axis else False,
        "progressive_x_force_safe": not any(row.get("accepted") and not row.get("force_safe") for row in progressive_rows),
        "all_pins_low_prioritizes_x": axis.get("all_pins_low_prioritizes_x") == "PASS" and recovery_timing.get("all_low_prioritizes_x") == "PASS" if axis else False,
        "scale_audit": axis.get("scale_audit") == "PASS" and scale_audit.get("status") == "PASS" if axis else False,
        "terminal_interlock_score": (
            axis.get("terminal_interlock_score") == "PASS" and terminal_score.get("status") == "PASS" and len(score_rows) > 0
        ) or (
            axis.get("progressive_x_advance") == "PASS" and len(progressive_rows) > 0 and len(score_rows) == 0
        ) if axis else False,
        "equal_interlock_dither": equal_dither.get("status") == "PASS" if axis else False,
        "minimum_v40_axis_checkpoint": int(axis.get("axis_successes", 0) or 0) >= 8 if axis else False,
        "false_seat_claims_zero": int(axis.get("false_seat_claims", 999)) == 0 if axis else False,
        "combined_false_positives_zero": combined_fp == 0 if key.get("status") == "PASS" else False,
        "nonzero_thresholds": combined.get("nonzero_thresholds") == "PASS",
        "runtime_firewall": firewall_report()["status"] == "PASS",
        "runtime_source_scan": source["status"] == "PASS",
        "development_blocked_until_axis": not development or development.get("not_run") or axis.get("status") == "PASS",
        "holdout_blocked_until_freeze": not holdout or holdout.get("not_run") or freeze.get("status") == "PASS",
    }
    downstream_ok = (
        nominal.get("open_loop_successes") == 3
        and nominal.get("ablation_successes") == 3
        and nominal.get("tactile_successes") == 3
        and axis.get("axis_successes") == 17
        and development.get("status") == "PASS"
        and holdout.get("status") == "PASS"
    )
    gate_ready = all(checks.values()) and downstream_ok
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "source_scan": source,
        "metrics": {
            "forensics": forensics,
            "geometry": geometry,
            "four_seat": four,
            "key_candidates": key_candidates,
            "key_validation": key,
            "combined": combined,
            "nominal": nominal,
            "axis": axis,
            "x_reseat_rows": x_rows,
            "progressive_x": progressive_x,
            "terminal_regrip": terminal_regrip,
            "scale_audit": scale_audit,
            "recovery_timing": recovery_timing,
            "terminal_score": terminal_score,
            "development": development,
            "freeze": freeze,
            "holdout": holdout,
        },
        "failure": (
            None
            if gate_ready
            else next((key_name for key_name, ok in checks.items() if not ok), None)
            or "axis_gate_failed"
        ),
    }
    (EVIDENCE_DIR / "v40_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    payload = validate()
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
