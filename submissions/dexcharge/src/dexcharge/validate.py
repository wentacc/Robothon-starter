from __future__ import annotations

import ast
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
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
        self.alias_stack: list[set[str]] = [set()]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self.function_stack.append(node.name)
        self.alias_stack.append(set())
        self.generic_visit(node)
        self.alias_stack.pop()
        self.function_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_Assign(self, node: ast.Assign) -> Any:
        self._record_aliases(node.targets, node.value)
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
                        self.issues.append(f"{self._relpath()}:{line}: forbidden assignment to {chain} in {current}")
                if isinstance(node, ast.Name) and node.id in self.alias_stack[-1]:
                    if current not in LEGAL_ASSIGNMENT_FUNCTIONS:
                        self.issues.append(f"{self._relpath()}:{line}: forbidden assignment through alias {node.id} in {current}")

    def _record_aliases(self, targets: list[ast.AST], value: ast.AST) -> None:
        if not isinstance(value, ast.Attribute) or value.attr not in FORBIDDEN_ATTRS:
            return
        current = self.function_stack[-1] if self.function_stack else "<module>"
        if current in LEGAL_ASSIGNMENT_FUNCTIONS:
            return
        for target in targets:
            if isinstance(target, ast.Name):
                self.alias_stack[-1].add(target.id)

    def _relpath(self) -> str:
        try:
            return str(self.path.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(self.path)


def scan_forbidden_assignments() -> list[str]:
    issues: list[str] = []
    for path in PROJECT_ROOT.rglob("*.py"):
        if ".venv" in path.parts or "__pycache__" in path.parts:
            continue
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
        "command": "python -m unittest discover -s tests",
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _load_metrics() -> dict[str, Any] | None:
    path = PROJECT_ROOT / "outputs" / "phase1_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nonblank(frame: np.ndarray) -> bool:
    return bool(np.max(frame) > np.min(frame))


def _video_status() -> dict[str, Any]:
    video_path = PROJECT_ROOT / "media" / "phase1_demo.mp4"
    keyframe_path = PROJECT_ROOT / "media" / "phase1_keyframes.png"
    manifest_path = PROJECT_ROOT / "outputs" / "phase1_demo_manifest.json"
    status = {
        "video_exists": video_path.exists(),
        "keyframes_exists": keyframe_path.exists(),
        "video_size_bytes": video_path.stat().st_size if video_path.exists() else 0,
        "keyframes_nonblank": False,
        "decodable": False,
        "first_frame_nonblank": False,
        "middle_frame_nonblank": False,
        "final_frame_nonblank": False,
        "manifest_exists": manifest_path.exists(),
    }
    if keyframe_path.exists():
        img = Image.open(keyframe_path)
        extrema = img.convert("L").getextrema()
        status["keyframes_nonblank"] = extrema[0] != extrema[1]
        status["keyframes_size"] = img.size
    if video_path.exists():
        try:
            reader = imageio.get_reader(video_path)
            frames = [frame for frame in reader]
            reader.close()
            if frames:
                status.update(
                    {
                        "decodable": True,
                        "frame_count": len(frames),
                        "height": int(frames[0].shape[0]),
                        "width": int(frames[0].shape[1]),
                        "first_frame_nonblank": _nonblank(frames[0]),
                        "middle_frame_nonblank": _nonblank(frames[len(frames) // 2]),
                        "final_frame_nonblank": _nonblank(frames[-1]),
                    }
                )
        except Exception as exc:
            status["decode_error"] = str(exc)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        status["manifest"] = manifest
        status["manifest_video_sha256_matches"] = video_path.exists() and manifest.get("video_sha256") == _sha256(video_path)
        status["manifest_keyframes_sha256_matches"] = keyframe_path.exists() and manifest.get("keyframes_sha256") == _sha256(keyframe_path)
    return status


def _read_rollouts() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "outputs" / "phase1_rollouts.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_comparison() -> list[dict[str, str]]:
    path = PROJECT_ROOT / "outputs" / "phase1_comparison.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_raw_records(metrics: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    records = _read_rollouts()
    comparison = _read_comparison()
    baseline = [r for r in records if r["controller"] == "OpenLoopBaseline"]
    tactile = [r for r in records if r["controller"] == "BlindTactileController"]
    baseline_seeds = sorted(int(r["seed"]) for r in baseline)
    tactile_seeds = sorted(int(r["seed"]) for r in tactile)
    expected = list(range(101, 117))
    raw = {
        "rollout_records": len(records),
        "comparison_rows": len(comparison),
        "baseline_successes": sum(1 for r in baseline if r["success"]),
        "tactile_successes": sum(1 for r in tactile if r["success"]),
        "failed_tactile_seeds": [int(r["seed"]) for r in tactile if not r["success"]],
        "hard_threshold_violations": sum(1 for r in records if r.get("force_threshold_violation")),
        "finite_state_pass": sum(1 for r in records if r.get("finite_state")),
        "worst_peak_force_n": max((float(r["peak_contact_force_n"]) for r in records), default=None),
    }
    if baseline_seeds != expected:
        failures.append(f"baseline seeds are {baseline_seeds}, expected {expected}")
    if tactile_seeds != expected:
        failures.append(f"tactile seeds are {tactile_seeds}, expected {expected}")
    if len(comparison) != 16:
        failures.append(f"comparison row count {len(comparison)} != 16")
    if raw["baseline_successes"] != metrics.get("baseline_successes"):
        failures.append("raw baseline success count does not match metrics")
    if raw["tactile_successes"] != metrics.get("tactile_successes"):
        failures.append("raw tactile success count does not match metrics")
    if raw["failed_tactile_seeds"] != [112, 115, 116]:
        failures.append(f"raw tactile failed seeds {raw['failed_tactile_seeds']} != [112, 115, 116]")
    if raw["hard_threshold_violations"] != metrics.get("hard_threshold_violation_count"):
        failures.append("raw hard-threshold violations do not match metrics")
    if raw["finite_state_pass"] != metrics.get("finite_state_pass_count"):
        failures.append("raw finite-state pass count does not match metrics")
    return raw


def validate_quality_gates(metrics: dict[str, Any] | None, video: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    details: dict[str, Any] = {}
    if metrics is None:
        return ["missing outputs/phase1_metrics.json"], details
    if metrics["model_counts"]["nbody"] <= 5 or metrics["model_counts"]["nsensor"] < 20:
        failures.append("model counts are below required meaningful threshold")
    exact_checks = {
        "baseline_attempts": (metrics.get("baseline_attempts"), 16),
        "baseline_successes": (metrics.get("baseline_successes"), 4),
        "tactile_attempts": (metrics.get("tactile_attempts"), 16),
        "paired_improvement": (metrics.get("paired_improvement"), 9),
        "hard_threshold_violation_count": (metrics.get("hard_threshold_violation_count"), 0),
        "finite_state_pass_count": (metrics.get("finite_state_pass_count"), 32),
    }
    for key, (actual, expected) in exact_checks.items():
        if actual != expected:
            failures.append(f"{key} {actual} != {expected}")
    if metrics.get("tactile_successes", 0) < 13:
        failures.append("tactile successes below 13")
    failed_tactile = [row["seed"] for row in metrics.get("paired_rows", []) if not row["tactile_success"]]
    if failed_tactile != [112, 115, 116]:
        failures.append(f"metrics tactile failed seeds {failed_tactile} != [112, 115, 116]")
    if metrics.get("worst_peak_contact_force", 999.0) > 23.0:
        failures.append(f"worst peak force {metrics.get('worst_peak_contact_force')} > 23 N")
    if metrics["deterministic_replay_status"]["status"] != "PASS":
        failures.append("deterministic replay failed")
    if len(metrics["deterministic_replay_status"].get("sampled_seeds", [])) != 16:
        failures.append("deterministic replay did not sample all 16 tactile seeds")
    details["raw_record_audit"] = _validate_raw_records(metrics, failures)

    calibration = _load_json(PROJECT_ROOT / "outputs" / "phase1c_sensor_calibration.json")
    details["sensor_calibration"] = calibration
    if not calibration:
        failures.append("missing outputs/phase1c_sensor_calibration.json")
    else:
        if calibration.get("status") != "PASS":
            failures.append("sensor calibration summary is not PASS")
        if not calibration.get("records_not_identical"):
            failures.append("sensor calibration records are identical")
        for side in ("left", "right", "top", "bottom"):
            if calibration.get("directions", {}).get(side, {}).get("status") != "PASS":
                failures.append(f"{side} sensor calibration is not PASS")

    wrong_key = _load_json(PROJECT_ROOT / "outputs" / "phase1c_wrong_key_negative_control.json")
    details["wrong_key_negative_control"] = {
        "status": wrong_key.get("status") if wrong_key else "MISSING",
        "task_success": wrong_key.get("task_success") if wrong_key else None,
        "insertion_depth_m": wrong_key.get("insertion_depth_m") if wrong_key else None,
    }
    if not wrong_key:
        failures.append("missing outputs/phase1c_wrong_key_negative_control.json")
    else:
        if wrong_key.get("status") != "PASS":
            failures.append("wrong-key negative control is not PASS")
        if wrong_key.get("task_success") is not False:
            failures.append("wrong-key task success is not false")
        if float(wrong_key.get("insertion_depth_m", 1.0)) >= 0.032:
            failures.append("wrong-key insertion depth reached success threshold")

    firewall = metrics.get("controller_information_firewall_test_result", {})
    if firewall.get("status") != "PASS":
        failures.append("controller information firewall is not PASS")
    registration = _load_json(PROJECT_ROOT / "registration.json")
    if not registration or registration.get("uuid") != "00000000-0000-0000-0000-000000000000":
        failures.append("registration UUID placeholder changed")

    if not video.get("decodable"):
        failures.append("MP4 is not decodable")
    for key in ("first_frame_nonblank", "middle_frame_nonblank", "final_frame_nonblank"):
        if not video.get(key):
            failures.append(f"video {key} is false")
    manifest = video.get("manifest")
    if not manifest:
        failures.append("missing demo manifest")
    else:
        if manifest.get("selected_seed") == 101:
            failures.append("demo still uses seed 101")
        if manifest.get("baseline_success") is not False or manifest.get("tactile_success") is not True:
            failures.append("demo manifest is not baseline-fail/tactile-pass")
        if manifest.get("metrics_json_sha256") != _sha256(PROJECT_ROOT / "outputs" / "phase1_metrics.json"):
            failures.append("demo manifest metrics hash does not match current metrics")
        for key, metric_key in (
            ("baseline_successes", "baseline_successes"),
            ("baseline_attempts", "baseline_attempts"),
            ("tactile_successes", "tactile_successes"),
            ("tactile_attempts", "tactile_attempts"),
            ("paired_improvement", "paired_improvement"),
            ("sensor_active_episodes", "sensor_active_episodes"),
        ):
            if manifest.get("final_card_values", {}).get(key) != metrics.get(metric_key):
                failures.append(f"demo manifest final-card {key} does not match metrics")
        if manifest.get("width") != video.get("width") or manifest.get("height") != video.get("height"):
            failures.append("demo manifest resolution does not match decoded video")
        if manifest.get("frame_count") != video.get("frame_count"):
            failures.append("demo manifest frame count does not match decoded video")
        if not video.get("manifest_video_sha256_matches") or not video.get("manifest_keyframes_sha256_matches"):
            failures.append("demo manifest media hashes do not match")
    return failures, details


def validate() -> dict[str, Any]:
    source_issues = scan_forbidden_assignments()
    test_result = run_unittest()
    metrics = _load_metrics()
    video = _video_status()
    gate_failures, gate_details = validate_quality_gates(metrics, video)
    if not video["video_exists"]:
        gate_failures.append("missing media/phase1_demo.mp4")
    if not video["keyframes_exists"] or not video["keyframes_nonblank"]:
        gate_failures.append("keyframe montage missing or blank")
    result = {
        "source_integrity_scan_type": "static_ast_source_scan",
        "source_integrity_issues": source_issues,
        "unittest": test_result,
        "quality_gate_failures": gate_failures,
        "quality_gate_details": gate_details,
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
