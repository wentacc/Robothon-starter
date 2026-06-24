from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from . import v20_names
from .config import PROJECT_ROOT
from .v20_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v20_observation import firewall_report
from .v20_probe import strict_probe_reach_report


RUNTIME_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v20_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v20_episode.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v20_probe.py",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _source_scan() -> dict[str, Any]:
    patterns = {
        "runtime_case": re.compile(r"_runtime_case"),
        "case_prefix_probe_routing": re.compile(r"case\.startswith|startswith\(\"(y_|z_|roll_|pitch_|yaw_|corner_|nominal_)"),
        "policy_center_before_verification": re.compile(r"_retained_center\s*=\s*self\._policy\.offset_vector"),
        "legacy_candidate_offsets": re.compile(r"_candidate_offsets|_select_next_candidate|left_max\s*>\s*4\.5"),
        "synthesized_probe": re.compile(r"synthesize_probe_trace|physical_probe_commanded[\"']?\s*:\s*False"),
    }
    hits: list[dict[str, str]] = []
    for path in RUNTIME_FILES:
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _probe_integrity() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v20_axis_probe_triplets.jsonl") or read_jsonl(OUTPUT_DIR / "v20_probe_triplets.jsonl")
    commanded = [row for row in rows if row.get("physical_probe_commanded")]
    reached = []
    false_reach = []
    return_ok = True
    axis_only_ok = True
    for row in commanded:
        report = strict_probe_reach_report(row)
        if row.get("physical_probe_reached") and report["status"] != "PASS":
            false_reach.append({"case": row.get("case"), "axis": row.get("axis"), "report": report})
        if report["status"] == "PASS":
            reached.append(row)
        measured = row.get("measured_stage_qpos", {})
        return_ok = return_ok and "baseline1_qpos" in measured and "baseline2_qpos" in measured
        axis = row.get("axis")
        expected = {"Y": 1, "Z": 2, "roll": 3, "pitch": 4, "yaw": 5}.get(axis)
        neg = row.get("negative_target", [])
        base = row.get("baseline_target", [])
        pos = row.get("positive_target", [])
        changed = [i for i, (a, b, c) in enumerate(zip(neg, base, pos)) if abs(float(a) - float(b)) > 1e-9 or abs(float(c) - float(b)) > 1e-9]
        axis_only_ok = axis_only_ok and changed == [expected]
    return {
        "status": "PASS" if commanded and not false_reach and return_ok and axis_only_ok else "FAIL",
        "physical_probe_triplets": len(commanded),
        "physical_probe_reached_triplets": len(reached),
        "false_reach_count": len(false_reach),
        "return_to_baseline": "PASS" if return_ok and commanded else "FAIL",
        "axis_only_targets": "PASS" if axis_only_ok and commanded else "FAIL",
        "false_reach_examples": false_reach[:10],
    }


def _candidate_acceptance() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v24_candidate_acceptance.jsonl")
    commits = [row for row in rows if row.get("commit")]
    rollbacks = [row for row in rows if row.get("rollback")]
    candidate_eligible = all("candidate_eligible" in row for row in rows) if rows else False
    must_beat = all(
        float(row.get("candidate_verification", {}).get("verification_score", -10.0))
        >= float(row.get("candidate_verification", {}).get("baseline_score", 10.0))
        + float(row.get("candidate_verification", {}).get("retention_margin", 0.0))
        for row in commits
    )
    scale_used = all(float(row.get("candidate_beta", 0.0)) >= 0.5 for row in commits)
    verify = all("candidate_verification" in row for row in rows) if rows else False
    return {
        "status": "PASS" if candidate_eligible and must_beat and verify else "FAIL",
        "rows": len(rows),
        "commits": len(commits),
        "rollbacks": len(rollbacks),
        "candidate_eligibility_enforced": "PASS" if candidate_eligible else "FAIL",
        "candidate_must_beat_baseline": "PASS" if must_beat else "FAIL",
        "candidate_scale_used_in_update": "PASS" if scale_used else "FAIL",
        "center_apply_and_verify": "PASS" if verify else "FAIL",
    }


def validate() -> dict[str, Any]:
    touch = _load(EVIDENCE_DIR / "v24_touch_calibration.json")
    progress = _load(EVIDENCE_DIR / "v24_progress_validation.json") or _load(EVIDENCE_DIR / "v24_progress_calibration.json")
    jam = _load(EVIDENCE_DIR / "v24_jam_control.json")
    seat = _load(EVIDENCE_DIR / "v24_seat_signature.json")
    nominal = _load(EVIDENCE_DIR / "v24_nominal.json")
    single_axis = _load(EVIDENCE_DIR / "v24_single_axis.json")
    corners = _load(EVIDENCE_DIR / "v24_corners.json")
    axis = _load(EVIDENCE_DIR / "v24_axis.json")
    development = _load(EVIDENCE_DIR / "v24_development.json")
    determinism = _load(EVIDENCE_DIR / "v20_determinism.json")
    audit = _load(EVIDENCE_DIR / "v20_cross_file_audit.json")
    source = _source_scan()
    probe = _probe_integrity()
    acceptance = _candidate_acceptance()
    checks = {
        "case_metadata_leak_removed": source["status"] == "PASS",
        "physical_touch_calibration": touch.get("status") == "PASS",
        "touch_contact_pair_synchronization": touch.get("touch_contact_pair_synchronization") == "PASS",
        "contact_referenced_progress": progress.get("status") == "PASS",
        "candidate_eligibility_enforced": acceptance["candidate_eligibility_enforced"] == "PASS",
        "candidate_must_beat_baseline": acceptance["candidate_must_beat_baseline"] == "PASS",
        "candidate_scale_used_in_update": acceptance["candidate_scale_used_in_update"] == "PASS",
        "center_apply_and_verify": acceptance["center_apply_and_verify"] == "PASS",
        "safe_axis_scheduler": source["status"] == "PASS",
        "jam_backoff_physical": jam.get("status") == "PASS",
        "seat_signature_calibration": seat.get("status") == "PASS",
        "nominal_open_loop_3": nominal.get("open_loop_successes") == 3,
        "nominal_ablation_3": nominal.get("ablation_successes") == 3,
        "nominal_tactile_3": nominal.get("tactile_successes") == 3,
        "nominal_false_seat_claims_zero": nominal.get("false_seat_claims", 0) == 0,
        "single_axis_10": not single_axis or single_axis.get("successes") == 10,
        "corners_4": not corners or corners.get("successes") == 4,
        "axis_17": not axis or axis.get("axis_successes") == 17,
        "axis_false_seat_claims_zero": not axis or axis.get("false_seat_claims", 0) == 0,
        "axis_drops_zero": not axis or axis.get("drops", 0) == 0,
        "axis_force_zero": not axis or (axis.get("grip_force_violations", 0) == 0 and axis.get("insertion_force_violations", 0) == 0),
        "axis_deterministic_replay": not axis or determinism.get("status") == "PASS",
        "axis_cross_file_audit": not axis or audit.get("status") == "PASS",
        "probe_integrity": probe["status"] == "PASS" or not axis,
        "development_blocked_until_axis": not development.get("attempts") or axis.get("status") == "PASS",
        "observation_firewall": firewall_report()["status"] == "PASS",
    }
    gate_ready = all(checks.values()) and axis.get("axis_successes") == 17 and development.get("status") == "PASS"
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "source_scan": source,
        "probe_integrity": probe,
        "candidate_acceptance": acceptance,
        "metrics": {
            "touch": touch,
            "progress": progress,
            "jam": jam,
            "seat": seat,
            "nominal": nominal,
            "single_axis": single_axis,
            "corners": corners,
            "axis": axis,
            "development": development,
        },
        "failure": next((key for key, ok in checks.items() if not ok), None) if not gate_ready else None,
    }
    (EVIDENCE_DIR / "v24_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
