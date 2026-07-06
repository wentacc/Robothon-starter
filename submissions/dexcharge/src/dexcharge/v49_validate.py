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


def main() -> int:
    nominal = _load(EVIDENCE_DIR / "v49_nominal.json")
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    quick = _load(EVIDENCE_DIR / "v49_quick_grouped.json")
    gate = _load(EVIDENCE_DIR / "v49_quick_measurement_gate.json")
    fit = _load(EVIDENCE_DIR / "v49_survey_fit_quality.json")
    pose = _load(EVIDENCE_DIR / "v49_pose_fit.json")
    axis = _load(EVIDENCE_DIR / "v49_axis.json")
    official = _load(EVIDENCE_DIR / "v49_official_style_axis_3mm.json")
    decision = _load(EVIDENCE_DIR / "v49_decision_log.json")
    pecks = read_jsonl(OUTPUT_DIR / "v49_peck_samples.jsonl")
    y_profiles = read_jsonl(OUTPUT_DIR / "v49_survey_y_profile.jsonl")
    z_profiles = read_jsonl(OUTPUT_DIR / "v49_survey_z_profile.jsonl")
    two_depth = read_jsonl(OUTPUT_DIR / "v49_two_depth_centers.jsonl")
    aligned = read_jsonl(OUTPUT_DIR / "v49_aligned_insertions.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    survey_text = (PROJECT_ROOT / "src" / "dexcharge" / "v49_survey.py").read_text(encoding="utf-8")
    paths = _changed_paths()
    path_scope_ok = all(path.startswith("submissions/dexcharge/") for path in paths)
    quick_false = quick.get("quick_grouped_false_seat_claims", quick.get("false_seat_claims", 0))
    if quick_false == "not-run":
        quick_false_int = 0
    else:
        quick_false_int = _int(quick_false)
    axis_false = axis.get("false_seat_claims", 0)
    if axis_false == "not-run":
        axis_false_int = 0
    else:
        axis_false_int = _int(axis_false)
    false_claims = quick_false_int + axis_false_int
    checks = {
        "combined_interlock_calibration": combined.get("status") == "PASS" or combined.get("combined_interlock") == "PASS",
        "runtime_physical_interlock": "combined_interlock_decision" in controller_text and "_seat_evidence_ok" in controller_text,
        "survey_state_machine": all(
            token in controller_text
            for token in (
                "SURVEY_PREP",
                "SURVEY_Y_LINE",
                "SURVEY_Z_LINE",
                "SURVEY_FIT_MOUTH_CENTER",
                "SURVEY_THROAT_REFINE_PREP",
                "SURVEY_THROAT_CENTER_MEASURE",
                "SURVEY_FIT_AXIS",
                "SURVEY_APPLY_POSE",
                "SURVEY_ALIGNED_INSERT",
            )
        ),
        "survey_module": all(name in survey_text for name in ("fit_parabolic_center", "fit_axis_from_two_depth_centers", "combine_pose_estimates")),
        "pecks_recorded": len(pecks) > 0,
        "fit_quality": fit.get("status") == "PASS",
        "quick_measurement_gate": gate.get("status") == "PASS",
        "no_false_claims": false_claims == 0,
        "nominal_open_loop": _int(nominal.get("open_loop_successes")) == 3,
        "nominal_ablation": _int(nominal.get("ablation_successes")) == 3,
        "nominal_tactile": _int(nominal.get("tactile_successes")) == 3,
        "no_evaluator_pose_runtime_gate": "evaluator_depth" not in controller_text and "socket pose" not in controller_text,
        "no_case_seed_routing": "case_name" not in controller_text and "hidden_perturbation" not in controller_text,
        "changed_path_scope": path_scope_ok,
    }
    quick_successes = _int(quick.get("quick_grouped_successes"))
    axis_successes = axis.get("axis_successes", "not-run")
    status = "PASS" if all(checks.values()) and quick_successes > 0 and isinstance(axis_successes, int) and axis_successes >= 8 else "FAIL"
    if not decision:
        if gate.get("status") != "PASS":
            decision = {
                "recommended_next_step": "release_packaging",
                "reason": "active tactile survey could not estimate socket pose accurately enough",
            }
        elif quick_successes <= 0:
            decision = {
                "recommended_next_step": "release_packaging",
                "reason": "pose estimate did not convert any quick grouped case",
            }
        elif isinstance(axis_successes, int) and axis_successes >= 8:
            decision = {
                "recommended_next_step": "continue_survey_gate_r",
                "reason": "axis checkpoint target reached",
            }
        else:
            decision = {
                "recommended_next_step": "release_packaging_or_one_micro_repair",
                "reason": "some conversion but below axis target",
            }
    payload = {
        "status": status,
        "checks": checks,
        "combined_interlock_calibration": "PASS" if checks["combined_interlock_calibration"] else "FAIL",
        "runtime_physical_interlock": "PASS" if checks["runtime_physical_interlock"] else "FAIL",
        "survey_state_machine": "PASS" if checks["survey_state_machine"] and checks["survey_module"] else "FAIL",
        "peck_samples": len(pecks),
        "valid_y_profiles": sum(1 for row in y_profiles if row.get("measurement_valid")),
        "valid_z_profiles": sum(1 for row in z_profiles if row.get("measurement_valid")),
        "survey_fit_quality": fit.get("status", "FAIL"),
        "two_depth_refinement": pose.get("status", "FAIL"),
        "quick_measurement_gate": gate.get("status", "FAIL"),
        "measurement_y_successes": gate.get("measurement_y_successes", "0/10"),
        "measurement_z_successes": gate.get("measurement_z_successes", "0/10"),
        "measurement_yaw_successes": gate.get("measurement_yaw_successes", "0/10"),
        "measurement_pitch_successes": gate.get("measurement_pitch_successes", "0/10"),
        "median_abs_y_error_mm": gate.get("median_abs_y_error_mm", "not-run"),
        "median_abs_z_error_mm": gate.get("median_abs_z_error_mm", "not-run"),
        "median_abs_yaw_error_deg": gate.get("median_abs_yaw_error_deg", "not-run"),
        "median_abs_pitch_error_deg": gate.get("median_abs_pitch_error_deg", "not-run"),
        "aligned_insertions": len(aligned),
        "quick_grouped_tactile": quick.get("quick_grouped_tactile", "not-run"),
        "quick_grouped_false_seat_claims": quick.get("quick_grouped_false_seat_claims", "not-run"),
        "official_style_axis_3mm": f"{official.get('successes', 'not-run')}/{official.get('total', 17)}" if official else "not-run",
        "false_seat_claims": false_claims,
        "nominal_open_loop": f"{nominal.get('open_loop_successes', 0)}/3",
        "nominal_ablation": f"{nominal.get('ablation_successes', 0)}/3",
        "nominal_tactile": f"{nominal.get('tactile_successes', 0)}/3",
        "single_axis_tactile": f"{axis.get('single_axis_successes', 'not-run')}/10" if axis and not axis.get("not_run") else "not-run",
        "corner_tactile": f"{axis.get('corner_successes', 'not-run')}/4" if axis and not axis.get("not_run") else "not-run",
        "axis_tactile": f"{axis.get('axis_successes', 'not-run')}/17" if axis and not axis.get("not_run") else "not-run",
        "failed_axis_cases": axis.get("failed_cases", []),
        "axis_drops": axis.get("drops", "not-run"),
        "axis_force_violations": axis.get("force_violations", "not-run"),
        "axis_deterministic_replay": "not-run",
        "axis_cross_file_audit": "not-run",
        "recommended_next_step": decision.get("recommended_next_step", "release_packaging"),
        "decision_reason": decision.get("reason"),
        "failure": "none" if status == "PASS" else ",".join(key for key, ok in checks.items() if not ok) or "gate_target_not_met",
        "changed_paths": paths,
    }
    (EVIDENCE_DIR / "v49_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
