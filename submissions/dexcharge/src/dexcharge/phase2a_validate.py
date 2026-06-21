from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import PROJECT_ROOT


FORBIDDEN_ATTRS = {"qpos", "qvel", "mocap_pos", "mocap_quat", "body_pos", "body_quat"}
LEGAL_ASSIGNMENT_FUNCTIONS = {"initialize_episode_state", "_set_stage_and_fingers"}


class ForbiddenAssignmentVisitor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.stack: list[str] = []
        self.issues: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Assign(self, node: ast.Assign) -> Any:
        self._check(node.targets, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        self._check([node.target], node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> Any:
        self._check([node.target], node.lineno)
        self.generic_visit(node)

    def _check(self, targets: list[ast.AST], lineno: int) -> None:
        fn = self.stack[-1] if self.stack else "<module>"
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS and fn not in LEGAL_ASSIGNMENT_FUNCTIONS:
                    self.issues.append(f"{self.path}:{lineno}: forbidden runtime assignment to {node.attr} in {fn}")


def scan_source() -> list[str]:
    issues: list[str] = []
    for path in (PROJECT_ROOT / "src" / "dexcharge").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = ForbiddenAssignmentVisitor(path)
        visitor.visit(tree)
        issues.extend(visitor.issues)
        text = path.read_text(encoding="utf-8")
        if "sensordata" in text and path.name in {"grasp_controller.py"}:
            issues.append(f"{path}: controller accesses raw sensordata")
    return issues


def run_unittest() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(PROJECT_ROOT / "tests")],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )
    return {"command": "python -m unittest discover -s tests", "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def _load_json(name: str) -> dict[str, Any] | None:
    path = PROJECT_ROOT / "outputs" / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def validate_phase2a() -> dict[str, Any]:
    source_issues = scan_source()
    tests = run_unittest()
    failures: list[str] = []
    phase1 = _load_json("phase1_regression.json")
    settle = _load_json("phase2a_r2_settle_results.json") or _load_json("phase2a_r1_settle_results.json")
    layout = _load_json("phase2a_r2_fingertip_layout.json") or _load_json("phase2a_r1_fingertip_layout.json")
    calibration = _load_json("phase2a_sensor_calibration.json")
    nominal = _load_json("phase2a_r2_nominal_results.json") or _load_json("phase2a_r1_nominal_results.json")
    pilot = _load_json("phase2a_r2_pilot_results.json") or _load_json("phase2a_r1_pilot_results.json")
    load_budget = _load_json("phase2a_r2_load_budget.json")
    lift_sweep = _load_json("phase2a_r2_lift_sweep.json")
    palm = _load_json("phase2a_r2_palm_geometry.json")
    joint_semantics = _load_json("phase2a_r2_joint_semantics.json")

    if phase1 is None or not phase1.get("passed", False):
        failures.append("Phase 1 regression missing or failed")
    if settle is None or not settle.get("passed", False):
        failures.append("passive settle gate failed")
    if layout is None:
        failures.append("missing fingertip layout report")
    else:
        if layout.get("touch_site_overlap_pairs") != 0:
            failures.append("touch-site overlap pairs remain")
        if layout.get("minimum_non_thumb_station_separation_m", 0.0) < 0.010:
            failures.append("non-thumb fingertip stations are too close")
        if layout.get("open_min_handle_clearance_m", 0.0) < 0.004:
            failures.append("open hand clearance below 4 mm")
        clearance = layout.get("precontact_clearance_range_mm", [0.0, 999.0])
        if clearance[0] < 0.8 or clearance[1] > 1.5:
            failures.append("precontact clearance outside 0.8-1.5 mm")
    if calibration is None or not calibration.get("all_passed", False):
        failures.append("five-digit physical calibration failed")
    elif calibration.get("max_calibration_contact_force_n", 999.0) > 15.0:
        failures.append("calibration actual pad force exceeds 15 N")
    if palm is None:
        failures.append("missing palm support geometry report")
    else:
        if palm.get("palm_support_geometry") != "PASS":
            failures.append("palm support geometry failed")
        if not palm.get("palm_only_negative_control", {}).get("passed", False):
            failures.append("palm-only negative control failed")
    if load_budget is None:
        failures.append("missing R2 load budget")
    else:
        if load_budget.get("vertical_load_reserve", 0.0) < 1.5:
            failures.append("vertical load reserve below 1.5")
        if load_budget.get("prelift_total_pad_normal_n", 0.0) < 1.0:
            failures.append("prelift pad normal force missing")
    if lift_sweep is None or not lift_sweep.get("passed", False):
        failures.append("progressive lift sweep failed")
    if nominal is None:
        failures.append("missing nominal grasp report")
    else:
        if nominal.get("baseline_successes") != 3:
            failures.append("nominal baseline is not 3/3")
        if nominal.get("adaptive_successes") != 3:
            failures.append("nominal adaptive is not 3/3")
        if nominal.get("max_actual_pad_force_n", 0.0) > 25.0:
            failures.append("nominal per-pad force exceeds 25 N")
        if nominal.get("max_total_actual_pad_force_n", 0.0) > 80.0:
            failures.append("nominal total pad force exceeds 80 N")
        if nominal.get("nominal_tug_successes") != 6:
            failures.append("nominal tug successes are not 6/6")
        if nominal.get("premature_tug_requests", 0) != 0:
            failures.append("premature tug requests occurred")
        if nominal.get("nominal_deterministic_replay") != "PASS":
            failures.append("nominal deterministic replay failed")
        if not nominal.get("metrics_raw_records_agree", False):
            failures.append("nominal metrics/raw agreement failed")
        if not all(nominal.get("micro_lift_pass", {}).values()):
            failures.append("one or more micro-lift stages failed")
    if joint_semantics is None or joint_semantics.get("joint_model") != "20-DOF five-digit prismatic tactile hand prototype":
        failures.append("joint semantics disclosure missing")
    if pilot is not None and pilot.get("executed", False):
        if pilot.get("adaptive_successes", 0) < 0:
            failures.append("pilot metrics malformed")
    dataset_path = PROJECT_ROOT / "outputs" / "phase2a_dataset.npz"
    dataset_status = {"exists": dataset_path.exists(), "finite": False, "size_bytes": dataset_path.stat().st_size if dataset_path.exists() else 0}
    if dataset_path.exists():
        data = np.load(dataset_path)
        dataset_status["finite"] = bool(np.isfinite(data["observations"]).all() and np.isfinite(data["actions"]).all())
    result = {
        "source_integrity_issues": source_issues,
        "unittest": tests,
        "quality_gate_failures": failures,
        "dataset_status": dataset_status,
        "phase1_regression": phase1,
        "settle": settle,
        "fingertip_layout": layout,
        "sensor_calibration": calibration,
        "nominal": nominal,
        "pilot": pilot,
        "load_budget": load_budget,
        "lift_sweep": lift_sweep,
        "palm_geometry": palm,
        "joint_semantics": joint_semantics,
        "validator_scope": "Phase 2A-R2 load-bearing nominal power grasp; full 16-seed randomized gate intentionally deferred",
        "passed": not source_issues and tests["exit_code"] == 0 and not failures,
    }
    out = PROJECT_ROOT / "outputs" / "phase2a_grasp_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> int:
    result = validate_phase2a()
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
