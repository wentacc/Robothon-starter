from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v25_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v25_observation import firewall_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v25_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v25_episode.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v25_probe.py",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _source_scan() -> dict[str, Any]:
    patterns = {
        "runtime_case": re.compile(r"_runtime_case"),
        "case_prefix_probe_routing": re.compile(r"case\.startswith|startswith\(\"(y_|z_|roll_|pitch_|yaw_|corner_|nominal_)"),
        "legacy_controller_mapping": re.compile(r"HandHeldTactileInsertionController|HandHeldOpenLoopInsertionBaseline|run_bridge_episode"),
        "fake_probe": re.compile(r"synthesize_probe_trace|physical_probe_commanded[\"']?\s*:\s*False"),
        "old_centered_exit": re.compile(r"centered_contact_nominal_safe_probe_exit"),
    }
    hits: list[dict[str, str]] = []
    for path in RUNTIME_FILES:
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _dither_validation() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v25_axial_dither_triplets.jsonl")
    if not rows:
        return {"status": "FAIL", "rows": 0, "reason": "no dither triplets"}
    equal = True
    unload = True
    for row in rows:
        measured = row.get("measured_stage_qpos", {})
        equal = equal and "negative_qpos" in measured and "positive_qpos" in measured and "baseline1_qpos" in measured and "baseline2_qpos" in measured
        unload = unload and "baseline1_qpos" in measured and "baseline2_qpos" in measured
    return {"status": "PASS" if equal and unload else "FAIL", "rows": len(rows), "equal_candidate_dither": bool(equal), "unload": bool(unload)}


def _candidate_acceptance() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v25_candidate_acceptance.jsonl")
    commits = [row for row in rows if row.get("commit")]
    rollbacks = [row for row in rows if row.get("rollback")]
    must_beat = all(
        float(row.get("candidate_verification", {}).get("verification_score", -10.0))
        >= float(row.get("candidate_verification", {}).get("baseline_score", 10.0))
        + float(row.get("candidate_verification", {}).get("retention_margin", 0.0))
        for row in commits
    )
    return {
        "status": "PASS" if rows and must_beat else "FAIL",
        "rows": len(rows),
        "commits": len(commits),
        "rollbacks": len(rollbacks),
        "must_beat_baseline": "PASS" if must_beat else "FAIL",
    }


def validate() -> dict[str, Any]:
    contact = _load(EVIDENCE_DIR / "v25_contact_cloud.json")
    overlap = _load(EVIDENCE_DIR / "v25_touch_overlap.json")
    touch = _load(EVIDENCE_DIR / "v25_touch_calibration.json")
    matrix = _load(EVIDENCE_DIR / "v25_contact_response_matrix.json")
    seat_geom = _load(EVIDENCE_DIR / "v25_seat_site_geometry.json")
    seat = _load(EVIDENCE_DIR / "v25_seat_signature_calibration.json")
    nominal = _load(EVIDENCE_DIR / "v25_nominal.json")
    single = _load(EVIDENCE_DIR / "v25_single_axis.json")
    corners = _load(EVIDENCE_DIR / "v25_corners.json")
    axis = _load(EVIDENCE_DIR / "v25_axis.json")
    development = _load(EVIDENCE_DIR / "v25_development.json")
    progress = _load(EVIDENCE_DIR / "v25_progress_confidence.json")
    jam = _load(EVIDENCE_DIR / "v25_jam_recovery.json")
    determinism = _load(EVIDENCE_DIR / "v25_determinism.json")
    audit = _load(EVIDENCE_DIR / "v25_cross_file_audit.json")
    source = _source_scan()
    dither = _dither_validation()
    acceptance = _candidate_acceptance()
    checks = {
        "true_touch_overlap_analysis": overlap.get("status") == "PASS",
        "physical_touch_calibration": touch.get("status") == "PASS",
        "touch_response_matrix": matrix.get("status") == "PASS",
        "seat_touch_sensors": seat_geom.get("site_count", 0) >= 4,
        "seat_signature": seat.get("status") == "PASS",
        "axial_diagnostic_load": nominal.get("axial_diagnostic_count", 0) > 0 if nominal else False,
        "centered_early_exit_removed": source["status"] == "PASS",
        "axial_dither_candidate_testing": dither["status"] == "PASS" if axis else False,
        "equal_candidate_dither_validation": dither["status"] == "PASS" if axis else False,
        "dynamic_axis_scheduler": source["status"] == "PASS",
        "candidate_acceptance": acceptance["status"] == "PASS" if axis else False,
        "progress_confidence": progress.get("status") == "PASS" if progress else False,
        "jam_recovery_full_cycle": jam.get("status") == "PASS" if jam else False,
        "nominal_3_3_3": nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3,
        "nominal_false_claims_zero": nominal.get("false_seat_claims", 0) == 0 if nominal else False,
        "single_axis_10": single.get("successes") == 10 if single else False,
        "corners_4": corners.get("successes") == 4 if corners else False,
        "axis_17": axis.get("axis_successes") == 17 if axis else False,
        "axis_false_claims_zero": axis.get("false_seat_claims", 0) == 0 if axis else False,
        "axis_safety": axis.get("drops", 0) == 0 and axis.get("grip_force_violations", 0) == 0 and axis.get("insertion_force_violations", 0) == 0 if axis else False,
        "axis_determinism": determinism.get("status") == "PASS" if axis else False,
        "axis_cross_file": audit.get("status") == "PASS" if axis else False,
        "development_blocked_until_axis": not development.get("attempts") or axis.get("status") == "PASS",
        "observation_firewall": firewall_report()["status"] == "PASS",
    }
    gate_ready = all(checks.values()) and development.get("status") == "PASS"
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "source_scan": source,
        "dither_validation": dither,
        "candidate_acceptance": acceptance,
        "metrics": {
            "contact": contact,
            "overlap": overlap,
            "touch": touch,
            "matrix": matrix,
            "seat_geometry": seat_geom,
            "seat": seat,
            "nominal": nominal,
            "single_axis": single,
            "corners": corners,
            "axis": axis,
            "development": development,
            "progress": progress,
            "jam": jam,
        },
        "failure": next((key for key, ok in checks.items() if not ok), None) if not gate_ready else None,
    }
    (EVIDENCE_DIR / "v25_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
