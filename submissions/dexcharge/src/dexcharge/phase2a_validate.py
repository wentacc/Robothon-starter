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
    settle = _load_json("phase2a_r1_settle_results.json")
    layout = _load_json("phase2a_r1_fingertip_layout.json")
    calibration = _load_json("phase2a_sensor_calibration.json")
    nominal = _load_json("phase2a_r1_nominal_results.json")
    pilot = _load_json("phase2a_r1_pilot_results.json")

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
    if calibration is None or not calibration.get("all_passed", False):
        failures.append("five-digit physical calibration failed")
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
        "validator_scope": "Phase 2A-R1 nominal recovery; full 16-seed randomized gate intentionally deferred",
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
