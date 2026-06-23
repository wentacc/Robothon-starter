from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import v20_names
from .v20_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v20_observation import firewall_report
from .v20_probe import strict_probe_reach_report


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _strict_probe_validation() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v20_probe_triplets.jsonl")
    if not rows:
        rows = read_jsonl(OUTPUT_DIR / "v20_axis_probe_triplets.jsonl")
    false_reach: list[dict[str, Any]] = []
    reached = 0
    commanded = 0
    axes = set()
    for index, row in enumerate(rows):
        if not row.get("physical_probe_commanded"):
            continue
        commanded += 1
        axes.add(row.get("axis"))
        report = strict_probe_reach_report(row)
        if report["status"] == "PASS":
            reached += 1
        if row.get("physical_probe_reached") and report["status"] != "PASS":
            false_reach.append({"index": index, "case": row.get("case"), "axis": row.get("axis"), "report": report})
    return {
        "status": "PASS" if commanded > 0 and reached == commanded and not false_reach else "FAIL",
        "physical_probe_triplets": commanded,
        "physical_probe_reached_triplets": reached,
        "subscale_false_reach_count": len(false_reach),
        "axes": sorted(str(axis) for axis in axes),
        "false_reach_examples": false_reach[:10],
    }


def _max_nominal_correction() -> dict[str, float | int]:
    rows = read_jsonl(OUTPUT_DIR / "v20_nominal_rollouts.jsonl")
    max_triplets = 0
    max_translation = 0.0
    max_rotation = 0.0
    for row in rows:
        if row.get("controller") != v20_names.TACTILE_PROBE:
            continue
        metrics = row.get("metrics", {})
        max_triplets = max(max_triplets, int(metrics.get("probe_triplet_count", 0)))
        center = [float(v) for v in metrics.get("retained_center_final", [0.0] * 6)]
        max_translation = max(max_translation, abs(center[1]) * 1000.0, abs(center[2]) * 1000.0)
        max_rotation = max(max_rotation, abs(center[3]) * 57.29577951308232, abs(center[4]) * 57.29577951308232, abs(center[5]) * 57.29577951308232)
    return {
        "nominal_max_probe_triplets": max_triplets,
        "nominal_max_retained_translation_mm": round(max_translation, 6),
        "nominal_max_retained_rotation_deg": round(max_rotation, 6),
    }


def validate() -> dict[str, Any]:
    nominal = _load(EVIDENCE_DIR / "v21_nominal.json") or _load(EVIDENCE_DIR / "v20_nominal.json")
    axis = _load(EVIDENCE_DIR / "v21_axis.json") or _load(EVIDENCE_DIR / "v20_axis.json")
    development = _load(EVIDENCE_DIR / "v21_development.json")
    holdout = _load(EVIDENCE_DIR / "v21_holdout.json")
    touch = _load(EVIDENCE_DIR / "v21_touch_calibration.json")
    score = _load(EVIDENCE_DIR / "v21_score_calibration.json")
    progress = _load(EVIDENCE_DIR / "v21_progress_estimator.json")
    seat = _load(EVIDENCE_DIR / "v21_seat_monitor_calibration.json")
    determinism = _load(EVIDENCE_DIR / "v20_determinism.json")
    audit = _load(EVIDENCE_DIR / "v20_cross_file_audit.json")
    strict = _strict_probe_validation()
    correction = _max_nominal_correction()
    checks = {
        "strict_probe_reach_validation": strict["status"] == "PASS",
        "physical_touch_calibration": touch.get("status") == "PASS",
        "measured_score_calibration": score.get("status") == "PASS",
        "zero_contact_symmetry_bug_removed": score.get("zero_contact_symmetry_bug_removed") is True,
        "signed_axis_features": score.get("signed_axis_features") is True,
        "nominal_open_loop_3": nominal.get("open_loop_successes") == 3,
        "nominal_ablation_3": nominal.get("ablation_successes") == 3,
        "nominal_tactile_3": nominal.get("tactile_successes") == 3,
        "nominal_false_seat_claims_zero": nominal.get("false_seat_claims", 0) == 0,
        "seat_monitor_calibration": seat.get("status") == "PASS",
        "axis_17": axis.get("axis_successes") == 17,
        "axis_false_seat_claims_zero": axis.get("false_seat_claims", 0) == 0,
        "axis_drops_zero": axis.get("drops", 0) == 0,
        "axis_force_zero": axis.get("grip_force_violations", 0) == 0 and axis.get("insertion_force_violations", 0) == 0,
        "wrong_key_rejection": axis.get("wrong_key_rejection") == "PASS",
        "axis_deterministic_replay": determinism.get("status") == "PASS",
        "axis_cross_file_audit": audit.get("status") == "PASS",
        "observation_firewall": firewall_report()["status"] == "PASS",
        "development_blocked_until_axis": not development.get("attempts"),
        "holdout_blocked_until_development": not holdout.get("attempts"),
    }
    gate_ready = all(checks.values())
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "strict_probe": strict,
        "nominal_correction": correction,
        "metrics": {
            "nominal": nominal,
            "axis": axis,
            "development": development,
            "holdout": holdout,
            "touch": touch,
            "score": score,
            "progress": progress,
            "seat": seat,
        },
        "failure": None if gate_ready else next((key for key, ok in checks.items() if not ok), "none"),
    }
    path = EVIDENCE_DIR / "v21_validation.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
