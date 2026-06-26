from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v35_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v35_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v35_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v35_interlock.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v35_observation.py",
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
    forensics = _load(EVIDENCE_DIR / "v35_v34_forensics.json")
    geometry = _load(EVIDENCE_DIR / "v35_frozen_seat_pin_geometry.json")
    four_seat = _load(EVIDENCE_DIR / "v35_four_seat_interlock_validation.json")
    key_candidates = _load(EVIDENCE_DIR / "v35_key_strip_candidates.json")
    key_validation = _load(EVIDENCE_DIR / "v35_key_strip_validation.json")
    combined = _load(EVIDENCE_DIR / "v35_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v35_nominal.json")
    axis = _load(EVIDENCE_DIR / "v35_axis.json")
    development = _load(EVIDENCE_DIR / "v35_development.json")
    freeze = _load(EVIDENCE_DIR / "v35_frozen_parameters.json")
    holdout = _load(EVIDENCE_DIR / "v35_holdout.json")
    source = _source_scan()
    key_rows = read_jsonl(OUTPUT_DIR / "v35_key_strip_calibration_raw.jsonl")
    checks = {
        "v34_forensics": forensics.get("status") == "PASS" and forensics.get("best_candidate_id") == "geom_012",
        "seat_pins_frozen": geometry.get("seat_pins_frozen_from_v34") == "PASS",
        "original_socket_geom_parity": geometry.get("original_socket_geom_parity") == "PASS",
        "connector_free_joint": geometry.get("connector_free_joint") == "PASS",
        "no_connector_hand_equality": int(geometry.get("connector_hand_equality_count", 0) or 0) == 0,
        "axis_alignment": geometry.get("axis_aligned_pin_builder") == "PASS",
        "initial_penetration": float(geometry.get("pin_initial_penetration_mm", 999.0)) <= 1e-6,
        "four_seat_rule": four_seat.get("status") == "PASS",
        "key_strip_candidate_count": int(key_candidates.get("key_strip_candidates", 0) or 0) >= 40,
        "key_strip_face_types": len(key_candidates.get("face_types", [])) >= 4,
        "key_strip_axes": len(key_candidates.get("axes", [])) >= 2,
        "key_strip_full_duration_rows": not key_rows or all(float(row.get("configured_max_time_s", 0.0) or 0.0) >= 25.0 for row in key_rows if row.get("positive_intended")),
        "key_strip_selected": key_validation.get("status") == "PASS",
        "combined_interlock": combined.get("status") == "PASS",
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
            "four_seat": four_seat,
            "key_candidates": key_candidates,
            "key_validation": key_validation,
            "combined": combined,
            "nominal": nominal,
            "axis": axis,
            "development": development,
            "freeze": freeze,
            "holdout": holdout,
        },
        "failure": next((key for key, ok in checks.items() if not ok), None) if not gate_ready else None,
    }
    (EVIDENCE_DIR / "v35_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    payload = validate()
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
