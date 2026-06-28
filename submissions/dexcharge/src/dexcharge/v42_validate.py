from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    forensics = _load(EVIDENCE_DIR / "v42_v40b_v41_forensics.json")
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    axis = _load(EVIDENCE_DIR / "v42_axis.json") or _load(EVIDENCE_DIR / "v40b_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    quick = _load(EVIDENCE_DIR / "v42_quick_grouped.json")
    detector = _load(EVIDENCE_DIR / "v42_leadin_jam_detector.json")
    leadin = _load(EVIDENCE_DIR / "v42_leadin_recovery.json")
    probe_escape = _load(EVIDENCE_DIR / "v42_probe_escape.json")
    grip = _load(EVIDENCE_DIR / "v42_terminal_grip_stabilization.json")
    leadin_rows = read_jsonl(OUTPUT_DIR / "v42_leadin_recovery_triplets.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    changed_paths = _load(EVIDENCE_DIR / "v42_changed_paths.json")
    checks = {
        "diagnostic_basis_v41": forensics.get("status") == "PASS" and forensics.get("v41_diagnostic_basis", {}).get("dominant_failure_class") == "INSUFFICIENT_X_ADVANCE",
        "combined_interlock_calibration": combined.get("status") == "PASS",
        "runtime_physical_interlock": "combined_interlock_decision(" in controller_text and "SEAT_CONFIRMED" in controller_text,
        "leadin_jam_detector": detector.get("status") == "PASS" and not detector.get("uses_evaluator_depth", True),
        "leadin_recovery": leadin.get("status") == "PASS" and len(leadin_rows) > 0,
        "leadin_score_separate": "def leadin_recovery_score" in controller_text and "terminal_interlock_score" in controller_text,
        "probe_escape": probe_escape.get("status") == "PASS",
        "severe_under_depth_recovery_coverage": axis.get("severe_under_depth_recovery_coverage") == "PASS",
        "grip_stabilization": grip.get("status") == "PASS" and int(grip.get("grip_stabilization_events", 0) or 0) > 0,
        "quick_grouped": quick.get("false_seat_claims") == 0 and int(quick.get("depth_improvements", 0) or 0) >= 3 if quick else False,
        "false_seat_claims_zero": axis.get("false_seat_claims") == 0,
        "nominal_open_loop": nominal.get("open_loop_successes") == 3,
        "nominal_ablation": nominal.get("ablation_successes") == 3,
        "nominal_tactile": nominal.get("tactile_successes") == 3,
        "minimum_v42_axis_checkpoint": int(axis.get("axis_successes", 0) or 0) >= 8,
        "no_drops_or_force_violations": int(axis.get("drops", 0) or 0) == 0 and int(axis.get("force_violations", 0) or 0) == 0,
        "no_hardware_threshold_changes": not forensics.get("hardware_changes", True) and not forensics.get("interlock_threshold_changes", True),
        "changed_path_scope": changed_paths.get("status", "PASS") == "PASS",
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    failure = "none" if status == "PASS" else next((key for key, value in checks.items() if not value), "unknown")
    payload: dict[str, Any] = {
        "status": status,
        "gate_r_ready": "PASS" if status == "PASS" and axis.get("axis_successes") == 17 else "FAIL",
        "failure": failure,
        "checks": checks,
        "metrics": {
            "forensics": forensics,
            "combined": combined,
            "nominal": nominal,
            "axis": axis,
            "quick_grouped": quick,
            "leadin": leadin,
            "probe_escape": probe_escape,
            "grip_stabilization": grip,
        },
    }
    (EVIDENCE_DIR / "v42_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
