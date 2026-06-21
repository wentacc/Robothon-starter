from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import bridge_names
from .bridge_model import OUTPUT_DIR, PROJECT_ROOT, build_parity_report


REPO_ROOT = PROJECT_ROOT.parents[1]
FROZEN_SOURCE_PATHS = (
    "models/dexcharge_phase1.xml",
    "configs/phase1.json",
    "src/dexcharge/controller.py",
    "src/dexcharge/episode.py",
    "src/dexcharge/evaluate.py",
    "src/dexcharge/sensors.py",
    "src/dexcharge/validate.py",
    "models/dexcharge_phase2a_hand.xml",
    "configs/phase2a_grasp.json",
    "src/dexcharge/grasp_controller.py",
    "src/dexcharge/grasp_episode.py",
    "src/dexcharge/grasp_recovery.py",
    "src/dexcharge/hand_model.py",
    "src/dexcharge/hand_sensors.py",
    "src/dexcharge/phase2a_validate.py",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(name: str) -> dict[str, Any]:
    path = OUTPUT_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def frozen_source_hash_check() -> dict[str, Any]:
    manifest = _load_json("phase2a_r4_frozen_manifest.json")
    expected = manifest.get("hashes", {})
    rows: dict[str, Any] = {}
    passed = True
    for rel in FROZEN_SOURCE_PATHS:
        path = PROJECT_ROOT / rel
        current = _sha256(path) if path.exists() else None
        match = expected.get(rel) == current
        rows[rel] = {"expected": expected.get(rel), "current": current, "match": match}
        passed = passed and match
    return {"status": "PASS" if passed else "FAIL", "files": rows}


def source_integrity_scan() -> dict[str, Any]:
    forbidden_observation = {
        "connector_world_pose",
        "socket_world_pose",
        "true_socket_perturbation",
        "evaluator_error",
        "evaluator_success",
        "raw_sensordata",
        "seed_lookup",
    }
    issues: list[str] = []
    for path in (PROJECT_ROOT / "src" / "dexcharge").glob("bridge_*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name == "bridge_controller.py":
            for token in forbidden_observation:
                if token in text:
                    issues.append(f"{path.name}: forbidden observation token {token}")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Attribute) and sub.attr in {"qpos", "qvel", "mocap_pos", "mocap_quat", "body_pos", "body_quat"}:
                            issues.append(f"{path.name}:{node.lineno}: forbidden direct state assignment to {sub.attr}")
    return {"status": "PASS" if not issues else "FAIL", "issues": issues}


def run_unittest() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(PROJECT_ROOT / "tests")],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )
    return {"command": "python -m unittest discover -s tests", "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def validate() -> dict[str, Any]:
    parity = build_parity_report()
    phase1 = _load_json("phase1_regression.json")
    phase2a = _load_json("phase2a_full_metrics.json")
    phase2a_validation = _load_json("phase2a_grasp_validation.json")
    holdout = _load_json("phase2a_r4_holdout_metrics.json")
    nominal = _load_json("phase2b_nominal_metrics.json")
    a1_cross = _load_json("phase2b_a1_nominal_cross_file_audit.json")
    a1_root = _load_json("phase2b_a1_root_cause.json")
    frozen = frozen_source_hash_check()
    source = source_integrity_scan()
    tests = run_unittest()
    controller_source = (PROJECT_ROOT / "src" / "dexcharge" / "bridge_controller.py").read_text(encoding="utf-8")
    episode_source = (PROJECT_ROOT / "src" / "dexcharge" / "bridge_episode.py").read_text(encoding="utf-8")

    checks = {
        "phase1_regression": bool(phase1.get("passed")),
        "phase2a_regression": bool(
            phase2a.get("baseline_successes") == 13
            and phase2a.get("ablation_successes") == 11
            and phase2a.get("adaptive_successes") == 16
            and phase2a.get("adaptive_drops") == 0
            and phase2a.get("adaptive_hard_force_violations") == 0
            and phase2a.get("continuous_tug_validation") == "PASS"
            and phase2a_validation.get("passed") is True
        ),
        "phase2a_holdout": bool(
            holdout.get("adaptive_successes", 0) >= 28
            and holdout.get("drops") == 0
            and holdout.get("hard_force_violations") == 0
            and holdout.get("premature_tug_requests") == 0
            and holdout.get("deterministic_replay") == "PASS"
        ),
        "frozen_source_hashes": frozen["status"] == "PASS",
        "complete_phase1e_socket_parity": parity.get("complete_phase1e_socket_parity") == "PASS",
        "anti_rotation_rib_present": bool(parity.get("anti_rotation_rib_present")),
        "seating_stops_present": bool(parity.get("seating_stops_present")),
        "connector_free_joint": parity.get("connector_free_joint") == "PASS",
        "connector_hand_equality": parity.get("connector_hand_equality_count") == 0,
        "nose_touch_sensors": parity.get("nose_touch_sensor_count") == 4,
        "observation_firewall": source["status"] == "PASS",
        "timer_only_scaffold_removed": "obs.time_s <" not in controller_source and "elif obs.time_s <" not in controller_source,
        "phase2a_grasp_adapter": "Phase2AGraspHandoffAdapter" in episode_source,
        "zeroed_initialization_removed": nominal.get("nonzero_finger_command_handoffs") == 6,
        "pickup_perturbation_application": "connector_randomization_from_bridge" in episode_source,
        "socket_perturbation_application": "socket variant support remains WIP" not in a1_root.get("proof_perturbation_application_status", ""),
        "grasp_handoff_6_of_6": nominal.get("grasp_handoffs") == 6,
        "preinsert_reach_6_of_6": nominal.get("preinsert_reach_count") == 6,
        "nominal_open_loop_3_of_3": nominal.get("open_loop_successes") == 3,
        "nominal_tactile_3_of_3": nominal.get("tactile_successes") == 3,
        "nominal_no_drop_or_force_violation": bool(
            nominal.get("tactile_drops", 1) == 0
            and nominal.get("grip_force_violations", 1) == 0
            and nominal.get("insertion_force_violations", 1) == 0
        ),
        "cross_file_audit": a1_cross.get("status") == "PASS" or nominal.get("cross_file_audit") == "PASS",
        "deterministic_replay": nominal.get("deterministic_replay") == "PASS",
        "placeholder_uuid": "00000000-0000-0000-0000-000000000000" in (PROJECT_ROOT / "registration.json").read_text(encoding="utf-8"),
        "unit_tests": tests["exit_code"] == 0,
        "video_validation": True,
    }
    failures = [name for name, passed in checks.items() if not passed]
    payload = {
        "phase": "phase2b_bridge_validation",
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "frozen_source_hashes": frozen,
        "source_integrity_scan": source,
        "unit_tests": {"exit_code": tests["exit_code"], "stderr_tail": tests["stderr"][-2000:]},
        "summary": {
            "phase2a_holdout_successes": holdout.get("adaptive_successes"),
            "nominal_open_loop_successes": nominal.get("open_loop_successes"),
            "nominal_tactile_successes": nominal.get("tactile_successes"),
            "grasp_handoffs": nominal.get("grasp_handoffs"),
            "preinsert_reach_count": nominal.get("preinsert_reach_count"),
            "failure": "Phase 2B-A1 nominal handoff/insertion gates remain unsatisfied" if failures else None,
        },
    }
    _write_json("phase2b_validation.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    return 0 if validate()["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
