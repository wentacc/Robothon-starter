from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .v19_observation import firewall_report


EVIDENCE_DIR = PROJECT_ROOT / "evidence"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _source_scan() -> dict[str, Any]:
    controller_files = [
        PROJECT_ROOT / "src" / "dexcharge" / "v19_insertion_controller.py",
        PROJECT_ROOT / "src" / "dexcharge" / "v19_probe_search.py",
        PROJECT_ROOT / "src" / "dexcharge" / "v19_episode.py",
    ]
    patterns = {
        "seed_specific_branch": re.compile(r"if\s+seed\s*=="),
        "raw_sensordata": re.compile(r"sensordata"),
        "model_data_controller_access": re.compile(r"\bMjModel\b|\bMjData\b"),
    }
    hits: list[dict[str, str]] = []
    for path in controller_files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": name})
    return {"status": "PASS" if not hits else "FAIL", "hits": hits}


def validate() -> dict[str, Any]:
    metrics = _load(EVIDENCE_DIR / "v19_metrics.json")
    nominal = _load(EVIDENCE_DIR / "v19_nominal.json")
    axis = _load(EVIDENCE_DIR / "v19_axis.json")
    development = _load(EVIDENCE_DIR / "v19_development.json")
    holdout = _load(EVIDENCE_DIR / "v19_holdout.json")
    probe = _load(EVIDENCE_DIR / "v19_probe_search.json")
    baseline = _load(EVIDENCE_DIR / "v19_baseline_manifest.json")
    task_suite = _load(EVIDENCE_DIR / "v19_task_suite.json")
    scan = _source_scan()
    probe_rows = _read_jsonl(OUTPUT_DIR / "v19_probe_trace.jsonl")
    physical_probe_rows = [row for row in probe_rows if row.get("physical_probe_commanded")]
    checks = {
        "official_fallback_manifest": baseline.get("status") == "PASS",
        "official_pr_338_unchanged": baseline.get("official_pr_not_modified") is True,
        "observation_firewall": firewall_report()["status"] == "PASS",
        "no_seed_lookup_or_raw_data": scan["status"] == "PASS",
        "nominal_tactile_3_of_3": nominal.get("tactile_successes") == 3,
        "nominal_open_loop_3_of_3": nominal.get("open_loop_successes") == 3,
        "axis_17_of_17": axis.get("axis_successes") == 17,
        "development_30_of_32": development.get("tactile_successes", 0) >= 30,
        "holdout_14_of_16": holdout.get("tactile_successes", 0) >= 14,
        "true_probe_physical_rows": bool(physical_probe_rows),
        "false_seat_claims_zero": (
            nominal.get("false_seat_claims", 0) == 0
            and axis.get("false_seat_claims", 0) == 0
            and development.get("false_seat_claims", 0) == 0
        ),
        "drops_zero": (
            nominal.get("drops", 0) == 0
            and axis.get("drops", 0) == 0
            and development.get("drops", 0) == 0
        ),
        "force_violations_zero": (
            nominal.get("grip_force_violations", 0) == 0
            and nominal.get("insertion_force_violations", 0) == 0
            and axis.get("grip_force_violations", 0) == 0
            and axis.get("insertion_force_violations", 0) == 0
            and development.get("grip_force_violations", 0) == 0
            and development.get("insertion_force_violations", 0) == 0
        ),
        "ten_stage_task_suite": task_suite.get("status") == "PASS",
    }
    target_ready = all(checks.values())
    payload = {
        "status": "TARGET_90_SIGNAL_READY" if target_ready else "NOT_READY",
        "target_90_signal_ready": "PASS" if target_ready else "FAIL",
        "checks": checks,
        "source_scan": scan,
        "coordinate_probe_count": len(probe_rows),
        "physical_coordinate_probe_count": len(physical_probe_rows),
        "failure": None if target_ready else _first_failure(checks, metrics),
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIR / "v19_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def _first_failure(checks: dict[str, bool], metrics: dict[str, Any]) -> str:
    for name, ok in checks.items():
        if not ok:
            if name == "axis_17_of_17":
                axis = metrics.get("axis", {})
                return f"Gate R failed at axis: {axis.get('axis_successes', 0)}/{axis.get('axis_total', 17)}"
            if name == "true_probe_physical_rows":
                return "true physical negative/baseline/positive probe commands are not integrated"
            return name
    return "none"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    payload = validate()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "TARGET_90_SIGNAL_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
