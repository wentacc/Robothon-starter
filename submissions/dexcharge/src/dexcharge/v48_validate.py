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


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return float(values[mid])
    return 0.5 * (float(values[mid - 1]) + float(values[mid]))


def _width(row: dict[str, Any], axis: str) -> float | None:
    value = row.get(f"width_{axis.lower()}")
    if value is not None:
        return float(value)
    pos = row.get(f"{axis.lower()}_pos_boundary")
    neg = row.get(f"{axis.lower()}_neg_boundary")
    if pos is None or neg is None:
        return None
    return abs(float(pos) - float(neg))


def main() -> int:
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    quick = _load(EVIDENCE_DIR / "v48_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v48_axis.json") or _load(EVIDENCE_DIR / "v47_axis.json")
    official_3mm = _load(EVIDENCE_DIR / "v48_official_style_axis_3mm.json")
    preload = _load(EVIDENCE_DIR / "v48_mouth_sweep_preload.json")
    detector = _load(EVIDENCE_DIR / "v48_boundary_detector_validation.json")
    flow = _load(EVIDENCE_DIR / "v48_state_flow_audit.json")
    decision = _load(EVIDENCE_DIR / "v48_decision_log.json")
    y_rows = read_jsonl(OUTPUT_DIR / "v48_mouth_boundary_y_sweeps.jsonl")
    z_rows = read_jsonl(OUTPUT_DIR / "v48_mouth_boundary_z_sweeps.jsonl")
    commit_rows = read_jsonl(OUTPUT_DIR / "v48_mouth_center_commits.jsonl")
    yaw_rows = read_jsonl(OUTPUT_DIR / "v48_mouth_yaw_estimates.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    paths = _changed_paths()
    path_scope_ok = all(path.startswith("submissions/dexcharge/") for path in paths)
    valid_y = [row for row in y_rows if row.get("measurement_valid") and (_width(row, "Y") or 0.0) >= 0.003]
    valid_z = [row for row in z_rows if row.get("measurement_valid") and (_width(row, "Z") or 0.0) >= 0.003]
    median_y = _median([_width(row, "Y") for row in valid_y if _width(row, "Y") is not None])
    median_z = _median([_width(row, "Z") for row in valid_z if _width(row, "Z") is not None])
    median_valid_width = min([value for value in (median_y, median_z) if value is not None], default=0.0)
    quick_successes = int(quick.get("quick_grouped_successes", 0) or 0)
    quick_total = int(quick.get("quick_grouped_total", 10) or 10)
    axis_successes = int(axis.get("axis_successes", 0) or 0)
    false_claims = int(axis.get("false_seat_claims", quick.get("false_seat_claims", 999)) or 0)
    quick_false_claims = int(quick.get("false_seat_claims", 0) or 0)
    invalid_commits = [
        row for row in commit_rows
        if not row.get("accepted")
        or (row.get("width_y") is not None and float(row.get("width_y")) < 0.003)
        or (row.get("width_z") is not None and float(row.get("width_z")) < 0.003)
        or not row.get("fresh_baseline")
    ]
    stale_or_force_primary = [
        row for row in y_rows + z_rows
        if (row.get("accepted") or row.get("measurement_valid"))
        and (
            not row.get("fresh_baseline")
            or any(bool((row.get(key) or {}).get("uses_total_force_as_primary")) for key in ("contact_signal_positive", "contact_signal_negative"))
        )
    ]
    checks = {
        "nominal_open_loop_3_3": int(nominal.get("open_loop_successes", 0) or 0) == 3,
        "nominal_ablation_3_3": int(nominal.get("ablation_successes", 0) or 0) == 3,
        "nominal_tactile_3_3": int(nominal.get("tactile_successes", 0) or 0) == 3,
        "false_seat_claims_zero": false_claims == 0 and quick_false_claims == 0,
        "quick_grouped_converted": quick_successes > 0,
        "axis_minimum_target": axis_successes >= 8,
        "mouth_sweep_preload": preload.get("status") == "PASS",
        "fresh_sweep_baseline": preload.get("fresh_baseline") == "PASS" and not stale_or_force_primary,
        "boundary_detector_side_specific": detector.get("status") == "PASS" and not detector.get("uses_total_force_as_primary", True),
        "valid_width": median_valid_width >= 0.003,
        "mouth_center_commits": bool(commit_rows) and not invalid_commits,
        "state_flow": flow.get("status") == "PASS",
        "official_style_axis_3mm_run": bool(official_3mm),
        "runtime_physical_interlock": "combined_interlock_decision" in controller_text,
        "no_evaluator_depth_runtime_gate": "evaluator_depth" not in controller_text and "insertion_depth_m" not in controller_text,
        "no_case_seed_routing": "case_name" not in controller_text and "hidden_perturbation" not in controller_text,
        "changed_path_scope": path_scope_ok,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    recommended = decision.get("recommended_next_step")
    if not recommended:
        if median_valid_width < 0.003 or quick_successes <= 0:
            recommended = "release_packaging"
        elif axis_successes >= 8:
            recommended = "continue_boundary_sweep_gate_r"
        else:
            recommended = "release_packaging_or_one_micro_repair"
    payload = {
        "status": status,
        "checks": checks,
        "combined_interlock_calibration": "PASS" if _load(EVIDENCE_DIR / "v36_combined_interlock_validation.json").get("status") == "PASS" or _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json").get("status") == "PASS" else "FAIL",
        "runtime_physical_interlock": "PASS" if checks["runtime_physical_interlock"] else "FAIL",
        "mouth_sweep_preload": "PASS" if checks["mouth_sweep_preload"] else "FAIL",
        "fresh_sweep_baseline": "PASS" if checks["fresh_sweep_baseline"] else "FAIL",
        "boundary_detector_side_specific": "PASS" if checks["boundary_detector_side_specific"] else "FAIL",
        "boundary_y_sweeps": len(y_rows),
        "boundary_z_sweeps": len(z_rows),
        "valid_y_boundaries": len(valid_y),
        "valid_z_boundaries": len(valid_z),
        "median_y_width_mm": round(1000.0 * median_y, 6) if median_y is not None else "not-run",
        "median_z_width_mm": round(1000.0 * median_z, 6) if median_z is not None else "not-run",
        "mouth_center_commits": len(commit_rows),
        "boundary_yaw_estimates": len(yaw_rows),
        "quick_grouped_tactile": f"{quick_successes}/{quick_total}",
        "quick_grouped_boundary_conversions": quick_successes,
        "quick_grouped_false_seat_claims": quick_false_claims,
        "official_style_axis_3mm": f"{official_3mm.get('successes', 'not-run')}/{official_3mm.get('total', 17)}" if official_3mm else "not-run",
        "axis_tactile": f"{axis_successes}/17",
        "recommended_next_step": recommended,
        "failure": "none" if status == "PASS" else ",".join(key for key, ok in checks.items() if not ok),
        "changed_paths": paths,
    }
    (EVIDENCE_DIR / "v48_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
