from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, REPO_ROOT


EVIDENCE_DIR = PROJECT_ROOT / "evidence"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _changed_paths() -> dict[str, Any]:
    try:
        output = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True)
    except Exception as exc:  # pragma: no cover
        return {"status": "FAIL", "error": str(exc), "paths": []}
    paths = [line[3:] if len(line) > 3 else line for line in output.splitlines() if line]
    outside = [path for path in paths if not path.startswith("submissions/dexcharge/")]
    payload = {"status": "PASS" if not outside else "FAIL", "paths": paths, "outside_scope": outside}
    (EVIDENCE_DIR / "v44_changed_paths.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> int:
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    quick = _load(EVIDENCE_DIR / "v44_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v44_axis.json") or _load(EVIDENCE_DIR / "v43_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    detector = _load(EVIDENCE_DIR / "v44_near_seat_detector.json")
    basin = _load(EVIDENCE_DIR / "v44_pin_basin_score.json")
    capture_rows = _read_jsonl(OUTPUT_DIR / "v44_near_seat_capture_triplets.jsonl")
    final_rows = _read_jsonl(OUTPUT_DIR / "v43_final_seat_advance.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    changed = _changed_paths()

    bad_capture_accepts = [
        row for row in capture_rows
        if row.get("commit") and float(row.get("min_seat_improvement", 0.0) or 0.0) < -0.005
    ]
    unsafe_final = [
        row for row in final_rows
        if row.get("accepted") and ((row.get("seat_regressed") and not row.get("interlock_valid")) or not row.get("force_safe", True))
    ]
    checks = {
        "combined_interlock_calibration": combined.get("status") == "PASS",
        "runtime_physical_interlock": "combined_interlock_decision(" in controller_text and "SEAT_CONFIRMED" in controller_text,
        "near_seat_detector": detector.get("status") == "PASS" and not detector.get("uses_evaluator_depth", True),
        "near_seat_capture": axis.get("near_seat_capture") == "PASS" and len(capture_rows) > 0,
        "pin_basin_score": basin.get("status") == "PASS" and "near_seat_pin_basin_score" in controller_text,
        "capture_uses_dedicated_score": "near_seat_pin_basin_score" in controller_text and "score_candidate(" not in controller_text.split("def _finish_near_seat_capture_triplet", 1)[-1].split("def _seat_evidence_ok", 1)[0],
        "no_bad_capture_accepts": not bad_capture_accepts,
        "final_success_requires_interlock": not unsafe_final,
        "quick_grouped_target": int(quick.get("quick_grouped_successes", 0) or 0) >= 3,
        "quick_grouped_capture": int(quick.get("near_seat_capture_cycles", 0) or 0) > 0,
        "quick_grouped_min_improvement": int(quick.get("cases_with_min_seat_improvement", 0) or 0) >= 3,
        "false_seat_claims_zero": int(axis.get("false_seat_claims", 999)) == 0,
        "nominal_gate": nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3,
        "minimum_v44_axis_checkpoint": int(axis.get("axis_successes", 0) or 0) >= 8,
        "no_drops_or_force_violations": int(axis.get("drops", 0) or 0) == 0 and int(axis.get("force_violations", 0) or 0) == 0,
        "changed_path_scope": changed.get("status") == "PASS",
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    payload = {
        "status": status,
        "checks": checks,
        "gate_r_ready": "PASS" if status == "PASS" and int(axis.get("axis_successes", 0) or 0) == 17 else "FAIL",
        "bad_capture_accepts": bad_capture_accepts,
        "unsafe_final_accepts": unsafe_final,
        "combined": combined,
        "nominal": nominal,
        "quick_grouped": quick,
        "axis": axis,
        "detector": detector,
        "pin_basin_score": basin,
        "changed_paths": changed,
    }
    (EVIDENCE_DIR / "v44_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
