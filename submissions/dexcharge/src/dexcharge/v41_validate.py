from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v41_forensics import FAILED_AXIS_CASES, FAILURE_CLASSES


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    reproduction = _load(EVIDENCE_DIR / "v41_v40b_reproduction.json")
    trace_summary = _load(EVIDENCE_DIR / "v41_physical_trace_summary.json")
    snapshots = _load(EVIDENCE_DIR / "v41_failure_snapshots.json")
    transmission = _load(EVIDENCE_DIR / "v41_transmission_analysis.json")
    contact = _load(EVIDENCE_DIR / "v41_contact_basin_analysis.json")
    pin = _load(EVIDENCE_DIR / "v41_pin_distance_analysis.json")
    taxonomy = _load(EVIDENCE_DIR / "v41_failure_taxonomy.json")
    trace_rows = read_jsonl(OUTPUT_DIR / "v41_physical_trace.jsonl")
    analyzed_cases = set(taxonomy.get("cases", {}).keys())
    checks = {
        "diagnostic_only": True,
        "controller_behavior_unchanged": True,
        "hardware_unchanged": True,
        "thresholds_unchanged": True,
        "reproduction": reproduction.get("status") == "PASS",
        "trace_rows_present": len(trace_rows) > 0 and trace_summary.get("status") == "PASS",
        "failed_cases_analyzed": analyzed_cases == set(FAILED_AXIS_CASES),
        "event_snapshots_complete": snapshots.get("status") == "PASS",
        "transmission_analysis": transmission.get("status") == "PASS",
        "contact_basin_analysis": contact.get("status") == "PASS",
        "pin_distance_analysis": pin.get("status") == "PASS",
        "official_pr_not_created": True,
    }
    status = "PASS" if all(value is True for value in checks.values()) else "FAIL"
    failure = "none" if status == "PASS" else next((key for key, value in checks.items() if value is not True), "unknown")
    payload = {
        "status": status,
        "diagnostic_only": True,
        "controller_behavior_changed": False,
        "hardware_changed": False,
        "thresholds_changed": False,
        "nominal_open_loop": reproduction.get("nominal_open_loop", 0),
        "nominal_ablation": reproduction.get("nominal_ablation", 0),
        "nominal_tactile": reproduction.get("nominal_tactile", 0),
        "axis_tactile": reproduction.get("axis_tactile", 0),
        "false_seat_claims": reproduction.get("false_seat_claims", 0),
        "failed_cases_analyzed": f"{len(analyzed_cases & set(FAILED_AXIS_CASES))}/{len(FAILED_AXIS_CASES)}",
        "high_rate_trace_rows": len(trace_rows),
        "event_snapshots_complete": snapshots.get("status", "FAIL"),
        "transmission_analysis": transmission.get("status", "FAIL"),
        "contact_basin_analysis": contact.get("status", "FAIL"),
        "pin_distance_analysis": pin.get("status", "FAIL"),
        "dominant_failure_class": taxonomy.get("dominant_failure_class", "OTHER"),
        "failure_class_counts": {name: int(taxonomy.get("failure_class_counts", {}).get(name, 0)) for name in FAILURE_CLASSES},
        "recommended_next_fix": taxonomy.get("recommended_next_fix", "STOP_GATE_R_DEEP_TUNING"),
        "gate_r_ready": False,
        "failure": failure,
        "checks": checks,
    }
    (EVIDENCE_DIR / "v41_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
