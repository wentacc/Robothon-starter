from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v20_episode import EVIDENCE_DIR, OUTPUT_DIR, read_jsonl
from .v20_observation import firewall_report
from .v20_probe import strict_probe_reach_report


V20_FILES = [
    PROJECT_ROOT / "src" / "dexcharge" / "v20_controller.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v20_episode.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v20_evaluate.py",
    PROJECT_ROOT / "src" / "dexcharge" / "v20_probe.py",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _source_scan() -> dict[str, Any]:
    patterns = {
        "synthesized_probe_trace": re.compile(r"synthesize_probe_trace"),
        "legacy_candidate_offsets": re.compile(r"_candidate_offsets"),
        "legacy_candidate_routing": re.compile(r"_select_next_candidate|left_max\s*>\s*4\.5|left_max\s*<=\s*2\.25"),
        "legacy_bridge_controller_mapping": re.compile(r"HandHeldTactileInsertionController|HandHeldOpenLoopInsertionBaseline|run_bridge_episode"),
        "seed_specific_branch": re.compile(r"if\s+seed\s*=="),
        "raw_sensordata": re.compile(r"sensordata"),
        "model_data_controller_access": re.compile(r"\bMjModel\b|\bMjData\b"),
    }
    hits: list[dict[str, str]] = []
    for path in V20_FILES:
        if not path.exists():
            hits.append({"file": path.name, "pattern": "missing"})
            continue
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if pattern.search(text):
                if name == "model_data_controller_access" and path.name != "v20_controller.py":
                    continue
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def _probe_integrity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    forbidden = {"connector_pose", "socket_pose", "evaluator_depth", "evaluator_error", "evaluator_success", "hidden_perturbation", "seed"}
    bad_rows: list[dict[str, Any]] = []
    axes = set()
    reached = 0
    for index, row in enumerate(rows):
        axis = str(row.get("axis"))
        axes.add(axis)
        physical = bool(row.get("physical_probe_commanded"))
        recomputed = strict_probe_reach_report(row)
        row_reached = bool(row.get("physical_probe_reached")) and recomputed["status"] == "PASS"
        reached += int(physical and row_reached)
        measured = row.get("measured_stage_qpos", {})
        has_return = "baseline1_qpos" in measured and "baseline2_qpos" in measured
        neg = row.get("negative_target", [])
        base = row.get("baseline_target", [])
        pos = row.get("positive_target", [])
        changed = [i for i, (a, b, c) in enumerate(zip(neg, base, pos)) if abs(float(a) - float(b)) > 1e-9 or abs(float(c) - float(b)) > 1e-9]
        expected = {"Y": 1, "Z": 2, "roll": 3, "pitch": 4, "yaw": 5}.get(axis)
        axis_only = changed == [expected]
        aggregates = json.dumps(
            {
                "negative": row.get("negative_sensor_aggregate", {}),
                "baseline": row.get("baseline_sensor_aggregate", {}),
                "positive": row.get("positive_sensor_aggregate", {}),
            },
            sort_keys=True,
        )
        no_forbidden = not any(token in aggregates for token in forbidden)
        if not (physical and row_reached and has_return and axis_only and no_forbidden):
            bad_rows.append(
                {
                    "index": index,
                    "case": row.get("case"),
                    "axis": axis,
                    "physical": physical,
                    "reached": row_reached,
                    "has_return": has_return,
                    "axis_only": axis_only,
                    "safe_aggregates": no_forbidden,
                    "strict_reach_report": recomputed,
                }
            )
    return {
        "status": "PASS" if rows and not bad_rows else "FAIL",
        "triplets": len(rows),
        "reached_triplets": reached,
        "axes": sorted(axes),
        "bad_rows": bad_rows[:20],
        "return_to_baseline": "PASS" if rows and not any(row for row in bad_rows if not row.get("has_return", False)) else "FAIL",
    }


def validate() -> dict[str, Any]:
    preflight = _load(EVIDENCE_DIR / "v20_preflight.json")
    nominal = _load(EVIDENCE_DIR / "v20_nominal.json")
    axis = _load(EVIDENCE_DIR / "v20_axis.json")
    development = _load(EVIDENCE_DIR / "v20_development.json")
    holdout = _load(EVIDENCE_DIR / "v20_holdout.json")
    touch = _load(EVIDENCE_DIR / "v20_touch_observability.json")
    score = _load(EVIDENCE_DIR / "v20_score_calibration.json")
    progress = _load(EVIDENCE_DIR / "v20_progress_estimator.json")
    determinism = _load(EVIDENCE_DIR / "v20_determinism.json")
    audit = _load(EVIDENCE_DIR / "v20_cross_file_audit.json")
    probe_summary = _load(EVIDENCE_DIR / "v20_probe_summary.json")
    probe_rows = read_jsonl(OUTPUT_DIR / "v20_probe_triplets.jsonl")
    source = _source_scan()
    probe = _probe_integrity(probe_rows)
    checks = {
        "official_pr_338_unchanged": preflight.get("official_pr_338_not_modified_by_v20") is True,
        "v19_wrapper_removed_from_v20_path": source["status"] == "PASS",
        "observation_firewall": firewall_report()["status"] == "PASS",
        "touch_observability": touch.get("status") == "PASS",
        "score_calibration": score.get("status") == "PASS",
        "progress_estimator": progress.get("status") == "PASS",
        "nominal_3_3_3": nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3,
        "physical_probe_integrity": probe["status"] == "PASS",
        "minimum_axis_probe_coverage": probe.get("reached_triplets", 0) >= 48,
        "axis_17_of_17": axis.get("axis_successes") == 17,
        "false_seat_claims_zero": (
            nominal.get("false_seat_claims", 0) == 0
            and axis.get("false_seat_claims", 0) == 0
            and development.get("false_seat_claims", 0) == 0
            and holdout.get("false_seat_claims", 0) == 0
        ),
        "axis_drops_zero": axis.get("drops", 0) == 0,
        "axis_force_zero": axis.get("grip_force_violations", 0) == 0 and axis.get("insertion_force_violations", 0) == 0,
        "wrong_key_rejection": axis.get("wrong_key_rejection") == "PASS",
        "axis_deterministic_replay": determinism.get("status") == "PASS",
        "axis_cross_file_audit": audit.get("status") == "PASS",
        "development_not_before_axis": not development.get("attempts") or axis.get("status") == "PASS",
        "development_gate": development.get("status") == "PASS",
        "holdout_not_before_freeze": not holdout.get("attempts") or (development.get("status") == "PASS" and _load(EVIDENCE_DIR / "v20_frozen_parameters.json").get("created_before_holdout") is True),
        "holdout_gate": holdout.get("status") == "PASS",
    }
    gate_ready = all(checks.values())
    payload = {
        "status": "GATE_R_READY" if gate_ready else "NOT_READY",
        "gate_r_ready": "PASS" if gate_ready else "FAIL",
        "checks": checks,
        "source_scan": source,
        "probe_integrity": probe,
        "probe_summary": probe_summary,
        "metrics": {
            "nominal": nominal,
            "axis": axis,
            "development": development,
            "holdout": holdout,
        },
        "failure": None if gate_ready else _first_failure(checks),
    }
    _write_path = EVIDENCE_DIR / "v20_validation.json"
    _write_path.parent.mkdir(parents=True, exist_ok=True)
    _write_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def _first_failure(checks: dict[str, bool]) -> str:
    for key, ok in checks.items():
        if not ok:
            return key
    return "none"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "GATE_R_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
