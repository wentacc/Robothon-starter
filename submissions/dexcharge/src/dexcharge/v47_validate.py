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
    except Exception:
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def main() -> int:
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    quick = _load(EVIDENCE_DIR / "v47_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v47_axis.json") or _load(EVIDENCE_DIR / "v45_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    official_3mm = _load(EVIDENCE_DIR / "v47_official_style_axis_3mm.json")
    boundary_detector = _load(EVIDENCE_DIR / "v47_boundary_detector.json")
    decision = _load(EVIDENCE_DIR / "v47_decision_log.json")
    y_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_y_sweeps.jsonl")
    z_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_z_sweeps.jsonl")
    commit_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_center_commits.jsonl")
    grip_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_grip_events.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    paths = _changed_paths()
    path_scope_ok = all(path.startswith("submissions/dexcharge/") for path in paths)
    quick_successes = int(quick.get("quick_grouped_successes", 0) or 0)
    quick_total = int(quick.get("quick_grouped_total", 10) or 10)
    axis_successes = int(axis.get("axis_successes", 0) or 0)
    false_claims = int(axis.get("false_seat_claims", quick.get("false_seat_claims", 999)) or 0)
    quick_false_claims = int(quick.get("false_seat_claims", 0) or 0)
    boundary_sweeps = len(y_rows) + len(z_rows)
    boundary_commits = len(commit_rows)
    commit_without_boundary = [
        row for row in commit_rows
        if not row.get("accepted") or row.get("center") is None or not row.get("force_safe") or not row.get("grip_valid")
    ]
    invalid_grip_sweeps = [row for row in y_rows + z_rows if row.get("grip_valid") is False and row.get("accepted")]
    checks = {
        "nominal_open_loop_3_3": int(nominal.get("open_loop_successes", 0) or 0) == 3,
        "nominal_ablation_3_3": int(nominal.get("ablation_successes", 0) or 0) == 3,
        "nominal_tactile_3_3": int(nominal.get("tactile_successes", 0) or 0) == 3,
        "false_seat_claims_zero": false_claims == 0 and quick_false_claims == 0,
        "quick_grouped_converted": quick_successes > 0,
        "axis_minimum_target": axis_successes >= 8,
        "boundary_detector": boundary_detector.get("status") == "PASS" and not boundary_detector.get("uses_evaluator_depth", True),
        "boundary_sweeps_executed": boundary_sweeps > 0,
        "boundary_center_commits": boundary_commits > 0,
        "boundary_commit_has_measured_boundary": not commit_without_boundary,
        "boundary_sweep_grip_safe": not invalid_grip_sweeps and bool(grip_rows),
        "official_style_axis_3mm_run": bool(official_3mm),
        "runtime_physical_interlock": "combined_interlock_decision" in controller_text,
        "no_evaluator_depth_runtime_gate": "evaluator_depth" not in controller_text and "insertion_depth_m" not in controller_text,
        "no_case_seed_routing": "case_name" not in controller_text and "hidden_perturbation" not in controller_text,
        "changed_path_scope": path_scope_ok,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    recommended = decision.get("recommended_next_step")
    if not recommended:
        recommended = "release_packaging" if quick_successes <= 0 else ("continue_boundary_sweep_gate_r" if axis_successes >= 8 else "release_packaging_or_one_micro_repair")
    payload = {
        "status": status,
        "checks": checks,
        "combined_interlock_calibration": "PASS" if _load(EVIDENCE_DIR / "v36_combined_interlock_validation.json").get("status") == "PASS" or _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json").get("status") == "PASS" else "FAIL",
        "runtime_physical_interlock": "PASS" if checks["runtime_physical_interlock"] else "FAIL",
        "boundary_detector": boundary_detector.get("status", "FAIL"),
        "boundary_y_sweeps": len(y_rows),
        "boundary_z_sweeps": len(z_rows),
        "boundary_both_sides_found_y": sum(1 for row in y_rows if row.get("both_boundaries_found")),
        "boundary_both_sides_found_z": sum(1 for row in z_rows if row.get("both_boundaries_found")),
        "boundary_center_commits": boundary_commits,
        "boundary_grip_events": len(grip_rows),
        "official_style_axis_3mm": f"{official_3mm.get('successes', 'not-run')}/{official_3mm.get('total', 17)}" if official_3mm else "not-run",
        "quick_grouped_tactile": f"{quick_successes}/{quick_total}",
        "axis_tactile": f"{axis_successes}/17",
        "recommended_next_step": recommended,
        "failure": "none" if status == "PASS" else ",".join(key for key, ok in checks.items() if not ok),
        "changed_paths": paths,
    }
    (EVIDENCE_DIR / "v47_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
