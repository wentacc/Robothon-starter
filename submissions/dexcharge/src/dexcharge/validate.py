from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from .config import PROJECT_ROOT


FORBIDDEN_ATTRS = {
    "qpos",
    "qvel",
    "mocap_pos",
    "mocap_quat",
    "body_pos",
    "body_quat",
}

LEGAL_ASSIGNMENT_FUNCTIONS = {"initialize_episode_state"}


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


class ForbiddenAssignmentVisitor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.function_stack: list[str] = []
        self.issues: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self.function_stack.append(node.name)
        self.generic_visit(node)
        self.function_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_Assign(self, node: ast.Assign) -> Any:
        self._check_targets(node.targets, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        self._check_targets([node.target], node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> Any:
        self._check_targets([node.target], node.lineno)
        self.generic_visit(node)

    def _check_targets(self, targets: list[ast.AST], line: int) -> None:
        current = self.function_stack[-1] if self.function_stack else "<module>"
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
                    chain = _attr_chain(node)
                    if current not in LEGAL_ASSIGNMENT_FUNCTIONS:
                        self.issues.append(f"{self.path}:{line}: forbidden assignment to {chain} in {current}")


def scan_forbidden_assignments() -> list[str]:
    issues: list[str] = []
    for path in (PROJECT_ROOT / "src" / "dexcharge").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = ForbiddenAssignmentVisitor(path)
        visitor.visit(tree)
        issues.extend(visitor.issues)
    return issues


def run_unittest() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(PROJECT_ROOT / "tests")],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )
    return {
        "command": f"{sys.executable} -m unittest discover -s {PROJECT_ROOT / 'tests'}",
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _load_metrics() -> dict[str, Any] | None:
    path = PROJECT_ROOT / "outputs" / "phase1_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _video_status() -> dict[str, Any]:
    video_path = PROJECT_ROOT / "media" / "phase1_demo.mp4"
    keyframe_path = PROJECT_ROOT / "media" / "phase1_keyframes.png"
    status = {
        "video_exists": video_path.exists(),
        "keyframes_exists": keyframe_path.exists(),
        "video_size_bytes": video_path.stat().st_size if video_path.exists() else 0,
        "keyframes_nonblank": False,
    }
    if keyframe_path.exists():
        img = Image.open(keyframe_path)
        extrema = img.convert("L").getextrema()
        status["keyframes_nonblank"] = extrema[0] != extrema[1]
        status["keyframes_size"] = img.size
    return status


def validate_quality_gates(metrics: dict[str, Any] | None) -> list[str]:
    failures: list[str] = []
    if metrics is None:
        return ["missing outputs/phase1_metrics.json"]
    if metrics["model_counts"]["nbody"] <= 5 or metrics["model_counts"]["nsensor"] < 20:
        failures.append("model counts are below required meaningful threshold")
    if metrics["finite_state_pass_count"] != metrics["baseline_attempts"] + metrics["tactile_attempts"]:
        failures.append("not all rollouts remained finite")
    if metrics["tactile_successes"] < 12 and metrics["mode"] == "full":
        failures.append("tactile controller did not reach 12/16 full-mode successes")
    if metrics["mode"] == "full" and metrics["paired_improvement"] < 4:
        failures.append("tactile controller did not win at least 4 more paired seeds")
    if metrics["mode"] == "full" and metrics["sensor_active_episodes"] < 12:
        failures.append("touch sensors did not activate in at least 12/16 tactile episodes")
    if metrics["deterministic_replay_status"]["status"] != "PASS":
        failures.append("deterministic replay failed")
    return failures


def validate() -> dict[str, Any]:
    source_issues = scan_forbidden_assignments()
    test_result = run_unittest()
    metrics = _load_metrics()
    gate_failures = validate_quality_gates(metrics)
    video = _video_status()
    if not video["video_exists"]:
        gate_failures.append("missing media/phase1_demo.mp4")
    if not video["keyframes_exists"] or not video["keyframes_nonblank"]:
        gate_failures.append("keyframe montage missing or blank")
    result = {
        "source_integrity_issues": source_issues,
        "unittest": test_result,
        "quality_gate_failures": gate_failures,
        "video_status": video,
        "passed": not source_issues and test_result["exit_code"] == 0 and not gate_failures,
    }
    out_path = PROJECT_ROOT / "outputs" / "phase1_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def main() -> int:
    result = validate()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
