from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    forensics = _load(EVIDENCE_DIR / "v40b_v40_forensics.json")
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    axis = _load(EVIDENCE_DIR / "v40b_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    quick5 = _load(EVIDENCE_DIR / "v40b_quick5.json")
    rollback = _load(EVIDENCE_DIR / "v40b_x_rollback.json")
    coverage = _load(EVIDENCE_DIR / "v40b_recovery_coverage.json")
    progressive = _load(EVIDENCE_DIR / "v40b_progressive_x_advance.json")
    progressive_rows = read_jsonl(OUTPUT_DIR / "v40b_progressive_x_advance.jsonl")
    rollback_rows = read_jsonl(OUTPUT_DIR / "v40b_x_rollback_events.jsonl")
    rejected_without_rollback = [
        row for row in progressive_rows
        if row.get("rollback_triggered") and not row.get("rollback_status")
    ]
    accepted_regressions = [
        row for row in progressive_rows
        if row.get("accepted_x_seat_regression")
    ]
    checks = {
        "forensics_recorded_v40_bug": forensics.get("accepted_x_seat_regressions", 0) > 0,
        "combined_interlock_calibration": combined.get("status") == "PASS",
        "nominal_open_loop": nominal.get("open_loop_successes") == 3,
        "nominal_ablation": nominal.get("ablation_successes") == 3,
        "nominal_tactile": nominal.get("tactile_successes") == 3,
        "strict_x_acceptance": axis.get("strict_x_acceptance") == "PASS" and not accepted_regressions,
        "accepted_x_regressions_zero": int(axis.get("accepted_x_seat_regressions", 999)) == 0,
        "rollback_for_rejected_x": rollback.get("status") == "PASS" and not rejected_without_rollback,
        "recovery_coverage": coverage.get("status") == "PASS",
        "quick5_false_seat_zero": quick5.get("false_seat_claims") == 0,
        "quick5_regressions_zero": quick5.get("accepted_x_seat_regressions") == 0,
        "false_seat_claims_zero": axis.get("false_seat_claims") == 0,
        "minimum_v40b_axis_checkpoint": int(axis.get("axis_successes", 0) or 0) >= 6,
        "development_blocked_until_axis": not _load(EVIDENCE_DIR / "v40_development.json") or int(axis.get("axis_successes", 0) or 0) == 17,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    failure = "none" if status == "PASS" else next((key for key, value in checks.items() if not value), "unknown")
    payload = {
        "status": status,
        "gate_r_ready": "PASS" if status == "PASS" and axis.get("axis_successes") == 17 else "FAIL",
        "failure": failure,
        "checks": checks,
        "metrics": {
            "forensics": forensics,
            "combined": combined,
            "nominal": nominal,
            "axis": axis,
            "quick5": quick5,
            "rollback": rollback,
            "coverage": coverage,
            "progressive": progressive,
            "rollback_rows": len(rollback_rows),
            "rejected_without_rollback": rejected_without_rollback,
        },
    }
    (EVIDENCE_DIR / "v40b_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
