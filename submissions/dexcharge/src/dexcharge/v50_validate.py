from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v40_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _changed_paths() -> list[str]:
    try:
        output = subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=PROJECT_ROOT.parent.parent, text=True)
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=PROJECT_ROOT.parent.parent, text=True)
    except Exception:
        return []
    return sorted({line.strip() for line in (output + "\n" + untracked).splitlines() if line.strip()})


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _false_claims(payload: dict[str, Any]) -> int:
    value = payload.get("false_seat_claims", 0)
    if value == "not-run":
        return 0
    return _int(value)


def main() -> int:
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v50_nominal.json")
    c_nom = _load(EVIDENCE_DIR / "v50_nominal_c_nom.json")
    stage_a = _load(EVIDENCE_DIR / "v50_stage_a_quick.json")
    gate = _load(EVIDENCE_DIR / "v50_stage_a_measurement_gate.json")
    stage_b = _load(EVIDENCE_DIR / "v50_stage_b_quick.json")
    axis = _load(EVIDENCE_DIR / "v50_axis.json")
    decision = _load(EVIDENCE_DIR / "v50_decision_log.json")
    config = _load(PROJECT_ROOT / "configs" / "v50_throat_bilateral_sweep.json")
    stage_a_sweeps = read_jsonl(OUTPUT_DIR / "v50_stage_a_throat_sweep_rows.jsonl")
    stage_b_sweeps = read_jsonl(OUTPUT_DIR / "v50_stage_b_throat_sweep_rows.jsonl")
    contacts = read_jsonl(OUTPUT_DIR / "v50_stage_a_throat_contact_geometry.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    paths = _changed_paths()
    path_scope_ok = all(path.startswith("submissions/dexcharge/") for path in paths)
    throat_cfg = config.get("throat_bilateral_sweep", {}) if isinstance(config, dict) else {}
    stage_a_bad_commits = [
        row
        for row in stage_a_sweeps
        if any(abs(float(v)) > 1e-9 for v in (row.get("submitted_retained_delta_yz") or [0.0, 0.0]))
    ]
    invalid_width_used = [
        row
        for row in stage_a_sweeps + stage_b_sweeps
        if not row.get("valid") and any(abs(float(v)) > 1e-9 for v in (row.get("submitted_retained_delta_yz") or [0.0, 0.0]))
    ]
    false_claims = _false_claims(stage_a) + _false_claims(stage_b) + _false_claims(axis)
    measurement_gate_pass = gate.get("measurement_gate") == "PASS"
    conversions = _int(stage_b.get("conversions", 0))
    axis_successes = axis.get("axis_successes", "not-run")
    if isinstance(axis_successes, str):
        axis_success_count = 0
    else:
        axis_success_count = _int(axis_successes)
    checks = {
        "combined_interlock_calibration": combined.get("status") == "PASS" or combined.get("combined_interlock") == "PASS",
        "runtime_physical_interlock": "combined_interlock_decision" in controller_text and "_seat_evidence_ok" in controller_text,
        "v49_survey_disabled_in_config": throat_cfg and not bool((config.get("active_tactile_survey", {}) if isinstance(config, dict) else {}).get("enabled", True)),
        "throat_state_machine": all(token in controller_text for token in ("THROAT_SWEEP_PREP", "THROAT_SWEEP_POS", "THROAT_SWEEP_NEG", "_throat_sweep_needed")),
        "c_nom_calibrated": c_nom.get("status") == "PASS" and bool(throat_cfg.get("nominal_window_centers_m")),
        "stage_a_no_commit": len(stage_a_bad_commits) == 0,
        "width_gate_enforced": len(invalid_width_used) == 0,
        "stage_a_measurement_gate": measurement_gate_pass or decision.get("recommended_next_step") == "release_packaging",
        "stage_b_gate_respected": measurement_gate_pass or bool(stage_b.get("not_run")),
        "contact_geometry_recorded": len(contacts) > 0,
        "nominal_open_loop": _int(nominal.get("open_loop_successes")) == 3,
        "nominal_ablation": _int(nominal.get("ablation_successes")) == 3,
        "nominal_tactile": _int(nominal.get("tactile_successes")) == 3,
        "no_false_claims": false_claims == 0,
        "changed_path_scope": path_scope_ok,
    }
    status = "PASS" if all(checks.values()) and measurement_gate_pass and conversions > 0 and axis_success_count >= 8 else "FAIL"
    payload = {
        "status": status,
        "checks": checks,
        "combined_interlock_calibration": "PASS" if checks["combined_interlock_calibration"] else "FAIL",
        "runtime_physical_interlock": "PASS" if checks["runtime_physical_interlock"] else "FAIL",
        "v49_survey_disabled": "PASS" if checks["v49_survey_disabled_in_config"] else "FAIL",
        "c_nom_calibration": c_nom.get("status", "FAIL"),
        "stage_a_no_commit": "PASS" if checks["stage_a_no_commit"] else "FAIL",
        "window_self_check_pass_cases": gate.get("window_self_check_pass_cases", 0),
        "measurement_accurate_cases": gate.get("measurement_accurate_cases", 0),
        "measurement_accuracy_fraction": gate.get("measurement_accuracy_fraction", 0.0),
        "measurement_gate": gate.get("measurement_gate", "FAIL"),
        "stage_b_conversion_gate": stage_b.get("conversion_gate", "not-run"),
        "conversions": conversions if not stage_b.get("not_run") else "not-run",
        "false_seat_claims": false_claims,
        "nominal_open_loop": f"{nominal.get('open_loop_successes', 0)}/3",
        "nominal_ablation": f"{nominal.get('ablation_successes', 0)}/3",
        "nominal_tactile": f"{nominal.get('tactile_successes', 0)}/3",
        "quick_grouped_tactile_stage_a": stage_a.get("quick_grouped_tactile", "not-run"),
        "quick_grouped_tactile_stage_b": stage_b.get("quick_grouped_tactile", "not-run"),
        "single_axis_tactile": f"{axis.get('single_axis_successes', 'not-run')}/10" if axis and not axis.get("not_run") else "not-run",
        "corner_tactile": f"{axis.get('corner_successes', 'not-run')}/4" if axis and not axis.get("not_run") else "not-run",
        "axis_tactile": f"{axis.get('axis_successes', 'not-run')}/17" if axis and not axis.get("not_run") else "not-run",
        "failed_axis_cases": axis.get("failed_cases", []),
        "axis_drops": axis.get("drops", "not-run"),
        "axis_force_violations": axis.get("force_violations", "not-run"),
        "recommended_next_step": decision.get("recommended_next_step", "release_packaging"),
        "decision_reason": decision.get("reason", "missing decision log"),
        "failure": "none" if status == "PASS" else ",".join(key for key, ok in checks.items() if not ok) or "gate_target_not_met",
        "changed_paths": paths,
    }
    (EVIDENCE_DIR / "v50_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
