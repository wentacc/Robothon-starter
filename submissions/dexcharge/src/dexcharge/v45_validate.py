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
    quick = _load(EVIDENCE_DIR / "v45_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v45_axis.json") or _load(EVIDENCE_DIR / "v44_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    official_3mm = _load(EVIDENCE_DIR / "v45_official_style_axis_3mm.json")
    handoff = _load(EVIDENCE_DIR / "v45_handoff_restore.json")
    deep_unlock = _load(EVIDENCE_DIR / "v45_deep_invalid_recovery_unlock.json")
    score = _load(EVIDENCE_DIR / "v45_leadin_centering_score.json")
    headroom = _load(EVIDENCE_DIR / "v45_headroom_and_budget.json")
    capture = _load(EVIDENCE_DIR / "v45_capture_budget.json")
    decision = _load(EVIDENCE_DIR / "v45_decision_log.json")
    score_rows = read_jsonl(OUTPUT_DIR / "v45_leadin_candidate_scores.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    paths = _changed_paths()
    path_scope_ok = all(path.startswith("submissions/dexcharge/") for path in paths)
    quick_successes = int(quick.get("quick_grouped_successes", 0) or 0)
    axis_successes = int(axis.get("axis_successes", 0) or 0)
    false_claims = int(axis.get("false_seat_claims", quick.get("false_seat_claims", 999)) or 0)
    checks = {
        "nominal_open_loop_3_3": int(nominal.get("open_loop_successes", 0) or 0) == 3,
        "nominal_ablation_3_3": int(nominal.get("ablation_successes", 0) or 0) == 3,
        "nominal_tactile_3_3": int(nominal.get("tactile_successes", 0) or 0) == 3,
        "false_seat_claims_zero": false_claims == 0 and int(quick.get("false_seat_claims", 0) or 0) == 0,
        "quick_grouped_converted": quick_successes > 0,
        "axis_minimum_target": axis_successes >= 8,
        "handoff_restore": handoff.get("status") == "PASS",
        "deep_invalid_recovery_unlock": deep_unlock.get("status") == "PASS",
        "leadin_centering_score": score.get("status") == "PASS" and bool(score_rows),
        "capture_budget_reduced": capture.get("status") == "PASS",
        "headroom_budget": headroom.get("status") == "PASS",
        "official_style_axis_3mm_run": bool(official_3mm),
        "no_progress_overweight": "900.0 * progress_response" not in controller_text,
        "no_evaluator_depth_runtime_gate": "evaluator_depth" not in controller_text and "insertion_depth_m" not in controller_text,
        "changed_path_scope": path_scope_ok,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    payload = {
        "status": status,
        "checks": checks,
        "combined_interlock_calibration": "PASS" if _load(EVIDENCE_DIR / "v36_combined_interlock_validation.json").get("status") == "PASS" or _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json").get("status") == "PASS" else "FAIL",
        "runtime_physical_interlock": "PASS" if "combined_interlock_decision" in controller_text else "FAIL",
        "handoff_restore": handoff.get("status", "FAIL"),
        "deep_invalid_recovery_unlock": deep_unlock.get("status", "FAIL"),
        "leadin_centering_score": score.get("status", "FAIL"),
        "capture_budget_reduced": capture.get("status", "FAIL"),
        "official_style_axis_3mm": f"{official_3mm.get('successes', 'not-run')}/{official_3mm.get('total', 17)}" if official_3mm else "not-run",
        "quick_grouped_tactile": f"{quick_successes}/{quick.get('quick_grouped_total', 10)}",
        "axis_tactile": f"{axis_successes}/17",
        "recommended_next_step": decision.get("recommended_next_step", "release_packaging" if quick_successes <= 0 else "one_more_targeted_repair_or_release_packaging"),
        "failure": "none" if status == "PASS" else ",".join(key for key, ok in checks.items() if not ok),
        "changed_paths": paths,
    }
    (EVIDENCE_DIR / "v45_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
