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
LEGAL_ASSIGNMENT_FUNCTIONS = {"initialize_episode_state"}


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
    metrics = _load_json("phase2a_grasp_metrics.json")
    failures: list[str] = []
    if metrics is None:
        failures.append("missing outputs/phase2a_grasp_metrics.json")
    else:
        if metrics["model_counts"]["nu"] < 26:
            failures.append("hand model has fewer than 26 actuators")
        if metrics["adaptive_successes"] < 14:
            failures.append("adaptive grasp did not reach 14/16")
        if metrics["paired_improvement"] < 4:
            failures.append("adaptive grasp did not improve by +4 paired seeds")
        if metrics["finite_state_pass_count"] != metrics["baseline_attempts"] + metrics["adaptive_attempts"]:
            failures.append("not all grasp rollouts were finite")
        if metrics["hard_grasp_force_violations"] != 0:
            failures.append("grasp force violation recorded")
        if metrics["deterministic_replay_status"]["status"] != "PASS":
            failures.append("deterministic replay failed")
    dataset_path = PROJECT_ROOT / "outputs" / "phase2a_dataset.npz"
    dataset_status = {"exists": dataset_path.exists(), "finite": False, "size_bytes": dataset_path.stat().st_size if dataset_path.exists() else 0}
    if dataset_path.exists():
        data = np.load(dataset_path)
        dataset_status["finite"] = bool(np.isfinite(data["observations"]).all() and np.isfinite(data["actions"]).all())
    else:
        failures.append("missing outputs/phase2a_dataset.npz")
    result = {
        "source_integrity_issues": source_issues,
        "unittest": tests,
        "quality_gate_failures": failures,
        "dataset_status": dataset_status,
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
