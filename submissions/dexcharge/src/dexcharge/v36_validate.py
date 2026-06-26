from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v36_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v36_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v36_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v36_interlock.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v36_observation.py",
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
    }
    hits: list[dict[str, str]] = []
    for path in RUNTIME_FILES:
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def validate() -> dict[str, Any]:
    forensics = _load(EVIDENCE_DIR / "v36_v35_forensics.json")
    geometry = _load(EVIDENCE_DIR / "v36_frozen_seat_pin_geometry.json") or _load(EVIDENCE_DIR / "v36_selected_interlock_geometry.json")
    four = _load(EVIDENCE_DIR / "v36_four_seat_interlock_validation.json")
    key_candidates = _load(EVIDENCE_DIR / "v36_key_strip_candidates.json")
    key = _load(EVIDENCE_DIR / "v36_key_strip_validation.json")
    combined = _load(EVIDENCE_DIR / "v36_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v36_nominal.json")
    axis = _load(EVIDENCE_DIR / "v36_axis.json")
    development = _load(EVIDENCE_DIR / "v36_development.json")
    freeze = _load(EVIDENCE_DIR / "v36_frozen_parameters.json")
    holdout = _load(EVIDENCE_DIR / "v36_holdout.json")
    four_rows = read_jsonl(OUTPUT_DIR / "v36_four_seat_calibration_raw.jsonl")
    key_rows = read_jsonl(OUTPUT_DIR / "v36_key_strip_calibration_raw.jsonl")
    source = _source_scan()
    key_calibrated = int(key.get("key_strip_calibrated_candidates", 0) or 0)
    combined_fp = int(key.get("combined_negative_false_positives", 999) or 0) if key else 999
    checks = {
        "v35_forensics": forensics.get("status") == "PASS" and int(forensics.get("calibrated_candidates", -1)) == 1,
        "seat_pins_frozen": geometry.get("seat_pins_frozen_from_v34") == "PASS",
        "original_socket_geom_parity": geometry.get("original_socket_geom_parity") == "PASS",
        "connector_free_joint": geometry.get("connector_free_joint") == "PASS",
        "no_connector_hand_equality": int(geometry.get("connector_hand_equality_count", 0) or 0) == 0,
        "initial_penetration": float(geometry.get("pin_initial_penetration_mm", 999.0)) <= 1e-6,
        "four_seat_full_calibration": len(four_rows) >= 50 and int(four.get("positive_total", 0) or 0) >= 20,
        "four_seat_rule": four.get("status") == "PASS",
        "key_strip_candidate_count": int(key_candidates.get("key_strip_candidates", 0) or 0) == 48,
        "key_strip_full_calibration": key_calibrated == 48 and len(key_rows) >= 48 * 11,
        "combined_evaluated": "combined_negative_false_positives" in key and "combined_positive_tp" in key,
        "selected_from_combined": not key.get("selected") or key.get("selected", {}).get("combined_negative_false_positives") == 0,
        "combined_interlock": combined.get("status") == "PASS",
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
            "development": development,
            "freeze": freeze,
            "holdout": holdout,
        },
        "failure": next((key_name for key_name, ok in checks.items() if not ok), None) if not gate_ready else None,
    }
    (EVIDENCE_DIR / "v36_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    payload = validate()
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
