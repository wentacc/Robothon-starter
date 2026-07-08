from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, REPO_ROOT
from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _int_value(payload: dict[str, Any], key: str, default: int = 999) -> int:
    value = payload.get(key, default)
    return default if value is None else int(value)


def _changed_paths() -> dict[str, Any]:
    try:
        output = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True)
    except Exception as exc:  # pragma: no cover
        return {"status": "FAIL", "error": str(exc), "paths": []}
    paths = [line[3:] if len(line) > 3 else line for line in output.splitlines() if line]
    outside = [path for path in paths if not path.startswith("submissions/dexcharge/")]
    payload = {"status": "PASS" if not outside else "FAIL", "paths": paths, "outside_scope": outside}
    (EVIDENCE_DIR / "v51_changed_paths.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> int:
    v51c_stage = _load(EVIDENCE_DIR / "v51c_stage_a.json")
    v51c_bench = _load(EVIDENCE_DIR / "v51c_thrust_bench.json")
    v51c_snapshots = _load(EVIDENCE_DIR / "v51c_progress_snapshots.json")
    stage_a = _load(EVIDENCE_DIR / "v51_stage_a.json")
    quick = _load(EVIDENCE_DIR / "v51_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v51_axis.json")
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    cage_rows = read_jsonl(OUTPUT_DIR / "v51_stage_a_cage_push_rows.jsonl")
    cage_trace = read_jsonl(OUTPUT_DIR / "v51_stage_a_cage_push_evaluator_trace.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    changed = _changed_paths()
    model_changes = [path for path in changed.get("paths", []) if "/models/" in path or path.endswith(".xml")]
    threshold_changes = [path for path in changed.get("paths", []) if path.endswith("v40_progressive_x_seat_advance.json")]
    v51c_mode = bool(v51c_stage)
    stage_a_pass = v51c_stage.get("status") == "PASS" if v51c_mode else stage_a.get("status") == "PASS"
    stage_b_allowed = bool(stage_a_pass)
    quick_ran = bool(quick)
    axis_ran = bool(axis)
    common_checks = {
        "combined_interlock_calibration": combined.get("status") == "PASS",
        "cage_push_state_machine_present": all(token in controller_text for token in ("CAGE_PUSH_RIB_RETRACT", "CAGE_PUSH_TAIL_RETRACT", "CAGE_PUSH_ADVANCE", "CAGE_PUSH_REGRIP")),
        "hardware_unchanged": not model_changes,
        "interlock_config_unchanged": not threshold_changes,
        "changed_path_scope": changed.get("status") == "PASS",
    }
    if v51c_mode:
        checks = {
            **common_checks,
            "v51c_stage_a_exists": bool(v51c_stage),
            "v51c_snapshots_complete": v51c_snapshots.get("status") == "PASS" and int(v51c_snapshots.get("snapshots_captured", 0) or 0) >= 4,
            "v51c_bench_grid_complete": int(v51c_bench.get("bench_variants_run", 0) or 0) >= 720,
            "v51c_false_claims_zero": _int_value(v51c_stage, "false_seat_claims", 0) == 0,
            "v51c_drop_risk_zero": _int_value(v51c_stage, "drop_risk_events", 0) == 0,
            "v51c_stop_rule_respected": bool(v51c_stage.get("stop_rule_triggered")) and not bool(v51c_stage.get("controller_transplant_performed")),
        }
        status = "PASS" if all(checks.values()) and stage_a_pass else "FAIL"
        failure = "none" if status == "PASS" else str(v51c_stage.get("stop_reason") or next((key for key, value in checks.items() if not value), "v51c_stage_a_stop_rule"))
    else:
        checks = {
            **common_checks,
            "controller_writes_ctrl_only": "data.ctrl" not in controller_text,
            "stage_a_exists": bool(stage_a),
            "stage_a_nominal_not_regressed": stage_a.get("nominal_tactile") == "3/3",
            "stage_a_drop_risk_zero": _int_value(stage_a, "drop_risk_events") == 0,
            "stage_a_false_claims_zero": _int_value(stage_a, "false_seat_claims") == 0,
            "stage_a_has_cage_evidence": bool(cage_rows or cage_trace or not stage_a_pass),
            "stage_a_stop_rule_respected": (not stage_a_pass) or (stage_b_allowed and (quick_ran or axis_ran)),
            "stage_b_false_claims_zero": int(quick.get("false_seat_claims", 0) or 0) == 0 and int(axis.get("false_seat_claims", 0) or 0) == 0,
        }
        status = "PASS" if all(checks.values()) and stage_a_pass else "FAIL"
        failure = "none" if status == "PASS" else next((key for key, value in checks.items() if not value), "stage_a_stop_rule")
    payload: dict[str, Any] = {
        "status": status,
        "failure": failure,
        "gate_r_ready": False,
        "checks": checks,
        "stage_a": stage_a,
        "v51c_stage_a": v51c_stage,
        "v51c_thrust_bench": v51c_bench,
        "v51c_progress_snapshots": v51c_snapshots,
        "quick_grouped": quick,
        "axis": axis,
        "cage_stage_a_rows": len(cage_rows),
        "cage_stage_a_evaluator_trace_rows": len(cage_trace),
        "hardware_changed": bool(model_changes),
        "thresholds_changed": bool(threshold_changes),
        "changed_paths": changed,
    }
    (EVIDENCE_DIR / "v51_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
