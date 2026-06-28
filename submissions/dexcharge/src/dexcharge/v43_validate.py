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
    root = REPO_ROOT
    changed: list[str] = []
    try:
        output = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        for line in output.splitlines():
            if not line:
                continue
            path = line[3:] if len(line) > 3 else line
            changed.append(path)
    except Exception as exc:  # pragma: no cover - defensive validation path
        return {"status": "FAIL", "error": str(exc), "paths": []}
    bad = [path for path in changed if not path.startswith("submissions/dexcharge/")]
    payload = {
        "status": "PASS" if not bad else "FAIL",
        "paths": changed,
        "outside_scope": bad,
    }
    (EVIDENCE_DIR / "v43_changed_paths.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> int:
    combined = _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    axis = _load(EVIDENCE_DIR / "v43_axis.json") or _load(EVIDENCE_DIR / "v42_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    quick = _load(EVIDENCE_DIR / "v43_quick_grouped.json")
    detector = _load(EVIDENCE_DIR / "v43_near_seat_handoff_detector.json")
    final = _load(EVIDENCE_DIR / "v43_final_seat_advance.json")
    final_rows = _read_jsonl(OUTPUT_DIR / "v43_final_seat_advance.jsonl")
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    changed = _changed_paths()

    unsafe_final_accepts = [
        row
        for row in final_rows
        if row.get("accepted")
        and (
            (row.get("seat_regressed") and not row.get("interlock_valid"))
            or not row.get("force_safe", True)
        )
    ]
    checks = {
        "combined_interlock_calibration": combined.get("status") == "PASS",
        "runtime_physical_interlock": "combined_interlock_decision" in controller_text and "_seat_evidence_ok" in controller_text,
        "near_seat_handoff_detector": detector.get("status") == "PASS" and not detector.get("uses_evaluator_depth", True),
        "final_seat_advance": final.get("status") == "PASS" and int(final.get("final_seat_advance_cycles", 0) or 0) > 0,
        "final_seat_success_requires_interlock": not unsafe_final_accepts,
        "quick_grouped_target": int(quick.get("quick_grouped_successes", 0) or 0) >= 3,
        "quick_grouped_depth_preserved": int(quick.get("depth_improvements", 0) or 0) >= 6,
        "false_seat_claims_zero": int(axis.get("false_seat_claims", 999)) == 0,
        "nominal_gate": nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3,
        "minimum_v43_axis_checkpoint": int(axis.get("axis_successes", 0) or 0) >= 8,
        "no_drops_or_force_violations": int(axis.get("drops", 0) or 0) == 0 and int(axis.get("force_violations", 0) or 0) == 0,
        "changed_path_scope": changed.get("status") == "PASS",
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    payload = {
        "status": status,
        "checks": checks,
        "gate_r_ready": "PASS" if status == "PASS" and int(axis.get("axis_successes", 0) or 0) == 17 else "FAIL",
        "unsafe_final_accepts": unsafe_final_accepts,
        "combined": combined,
        "nominal": nominal,
        "quick_grouped": quick,
        "axis": axis,
        "detector": detector,
        "final_seat_advance": final,
        "changed_paths": changed,
    }
    (EVIDENCE_DIR / "v43_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
