from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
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


def _sha256(name: str) -> str | None:
    path = PROJECT_ROOT / "outputs" / name
    if not path.exists():
        return None
    return _sha256_path(path)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _summary(payload: dict[str, Any] | None, keys: list[str]) -> dict[str, Any] | None:
    if payload is None:
        return None
    return {key: payload.get(key) for key in keys}


def _nonblank(frame: np.ndarray) -> bool:
    return bool(np.asarray(frame).std() > 1.0)


def validate_demo_video(r3_pilot: dict[str, Any] | None) -> dict[str, Any]:
    manifest_path = PROJECT_ROOT / "outputs" / "phase2a_demo_manifest.json"
    records_path = PROJECT_ROOT / "outputs" / "phase2a_demo_records.json"
    video_path = PROJECT_ROOT / "media" / "phase2a_grasp_demo.mp4"
    keyframes_path = PROJECT_ROOT / "media" / "phase2a_grasp_keyframes.png"
    result: dict[str, Any] = {
        "passed": False,
        "checks": {},
        "reason": None,
    }
    if not (manifest_path.exists() and records_path.exists() and video_path.exists() and keyframes_path.exists()):
        result["reason"] = "missing demo manifest, records, video, or keyframes"
        return result
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = json.loads(records_path.read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    checks["pilot_passed"] = bool(r3_pilot and r3_pilot.get("passed", False))
    checks["selected_seed_has_pair"] = int(manifest.get("selected_seed", -1)) in {201, 202, 203, 204, 205, 206, 207, 208}
    checks["checkpoint_status_pass"] = manifest.get("checkpoint_status") == "PASS"
    checks["baseline_terminal_fail"] = manifest.get("baseline_terminal_outcome") == "FAIL"
    checks["adaptive_terminal_pass"] = manifest.get("adaptive_terminal_outcome") == "PASS"
    checks["source_record_match"] = manifest.get("source_record_match") == "PASS" and all(row.get("source_record_match") == "PASS" for row in records)
    checks["metrics_hash_match"] = manifest.get("metrics_json_sha256") == _sha256_path(PROJECT_ROOT / "outputs" / "phase2a_r3_pilot_metrics.json")
    checks["records_hash_match"] = manifest.get("demo_records_sha256") == _sha256_path(records_path)
    checks["video_hash_match"] = manifest.get("video", {}).get("sha256") == _sha256_path(video_path)
    checks["keyframes_hash_match"] = manifest.get("keyframes", {}).get("sha256") == _sha256_path(keyframes_path)
    checks["final_card_matches_metrics"] = bool(
        r3_pilot
        and manifest.get("final_card_values", {}).get("baseline_successes") == r3_pilot.get("baseline_successes")
        and manifest.get("final_card_values", {}).get("adaptive_successes") == r3_pilot.get("adaptive_successes")
        and manifest.get("final_card_values", {}).get("adaptive_only_wins") == r3_pilot.get("adaptive_only_wins")
        and manifest.get("final_card_values", {}).get("hard_force_violations") == r3_pilot.get("hard_force_violations")
    )
    try:
        reader = imageio.get_reader(video_path)
        meta = reader.get_meta_data()
        frame_count = int(manifest.get("video", {}).get("frame_count", 0))
        first = reader.get_data(0)
        middle = reader.get_data(max(0, frame_count // 2))
        final = reader.get_data(max(0, frame_count - 1))
        reader.close()
        checks["video_decodes"] = True
        checks["video_nonblank"] = _nonblank(first) and _nonblank(middle) and _nonblank(final)
        checks["video_shape_matches"] = (
            int(first.shape[1]) == int(manifest.get("video", {}).get("width"))
            and int(first.shape[0]) == int(manifest.get("video", {}).get("height"))
            and float(meta.get("fps", manifest.get("video", {}).get("fps"))) > 0.0
        )
    except Exception as exc:  # pragma: no cover - diagnostic path
        checks["video_decodes"] = False
        checks["video_nonblank"] = False
        checks["video_shape_matches"] = False
        result["reason"] = str(exc)
    result["checks"] = checks
    result["manifest_summary"] = {
        "selected_seed": manifest.get("selected_seed"),
        "baseline_terminal_outcome": manifest.get("baseline_terminal_outcome"),
        "adaptive_terminal_outcome": manifest.get("adaptive_terminal_outcome"),
        "frame_count": manifest.get("video", {}).get("frame_count"),
        "duration_s": manifest.get("video", {}).get("duration_s"),
    }
    result["passed"] = all(checks.values())
    if not result["passed"] and result["reason"] is None:
        result["reason"] = "one or more video checks failed"
    return result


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
    r3_pilot = _load_json("phase2a_r3_pilot_metrics.json")
    metric_windows = _load_json("phase2a_r3_metric_window_validation.json")
    video = validate_demo_video(r3_pilot)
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
    if metric_windows is None or not metric_windows.get("passed", False):
        failures.append("R3 metric-window validation missing or failed")
    if joint_semantics is None or joint_semantics.get("joint_model") != "20-DOF five-digit prismatic tactile hand prototype":
        failures.append("joint semantics disclosure missing")
    if r3_pilot is None:
        failures.append("missing R3 pilot metrics")
    else:
        if not r3_pilot.get("executed", False):
            failures.append("R3 pilot was not executed")
        if r3_pilot.get("adaptive_successes", 0) < 6:
            failures.append("adaptive pilot success count below 6/8")
        if r3_pilot.get("adaptive_only_wins", 0) < 2:
            failures.append("adaptive-only pilot wins below 2")
        if r3_pilot.get("adaptive_drops", 99) != 0:
            failures.append("adaptive pilot drops occurred")
        if r3_pilot.get("hard_force_violations", 99) != 0:
            failures.append("pilot hard-force violations occurred")
        if r3_pilot.get("premature_tug_requests", 99) != 0:
            failures.append("pilot premature tug requests occurred")
        if r3_pilot.get("deterministic_replay") != "PASS":
            failures.append("pilot deterministic replay failed")
        if not r3_pilot.get("metrics_raw_records_agree", False):
            failures.append("pilot raw/CSV/metrics agreement failed")
        if not r3_pilot.get("adaptive_offset_changes_observed", False):
            failures.append("adaptive offset changes were not observed")
    if not video.get("passed", False):
        failures.append(f"authoritative demo video validation failed: {video.get('reason')}")
    cfg_path = PROJECT_ROOT / "configs" / "phase2a_grasp.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if float(cfg.get("controller", {}).get("adaptive_balance_increment", 0.0)) <= 0.0:
        failures.append("adaptive_balance_increment is zero")
    dataset_path = PROJECT_ROOT / "outputs" / "phase2a_dataset.npz"
    dataset_status = {"exists": dataset_path.exists(), "finite": False, "size_bytes": dataset_path.stat().st_size if dataset_path.exists() else 0}
    if dataset_path.exists():
        data = np.load(dataset_path)
        dataset_status["finite"] = bool(np.isfinite(data["observations"]).all() and np.isfinite(data["actions"]).all())
    artifact_hashes = {
        name: _sha256(name)
        for name in [
            "phase2a_r2_nominal_results.json",
            "phase2a_r3_metric_window_validation.json",
            "phase2a_r3_pilot_metrics.json",
            "phase2a_r3_pilot_comparison.csv",
            "phase2a_r3_pilot_rollouts.jsonl",
        ]
    }
    result = {
        "source_integrity_issues": source_issues,
        "unittest": {
            "command": tests["command"],
            "exit_code": tests["exit_code"],
            "stdout_tail": tests["stdout"][-2000:],
            "stderr_tail": tests["stderr"][-4000:],
        },
        "quality_gate_failures": failures,
        "dataset_status": dataset_status,
        "video_validation": video,
        "phase1_regression": _summary(phase1, ["passed", "baseline_successes", "tactile_successes", "paired_improvement"]),
        "settle": _summary(settle, ["passed", "successes", "attempts", "peak_settle_contact_force_n", "floor_contact_count"]),
        "fingertip_layout": _summary(layout, ["passed", "touch_site_overlap_pairs", "minimum_non_thumb_station_separation_mm", "precontact_clearance_range_mm"]),
        "sensor_calibration": _summary(calibration, ["all_passed", "max_calibration_contact_force_n"]),
        "nominal": _summary(nominal, ["passed", "baseline_successes", "adaptive_successes", "nominal_tug_successes", "premature_tug_requests", "nominal_deterministic_replay", "metrics_raw_records_agree"]),
        "metric_windows": _summary(metric_windows, ["passed", "checks"]),
        "pilot": _summary(r3_pilot, ["executed", "passed", "baseline_successes", "adaptive_successes", "adaptive_only_wins", "baseline_only_wins", "adaptive_drops", "hard_force_violations", "premature_tug_requests", "failed_adaptive_seeds", "deterministic_replay", "metrics_raw_records_agree", "max_successful_transport_drift_m", "max_successful_transport_orientation_drift_deg", "max_successful_tug_induced_drift_m", "seed206_recovery"]),
        "load_budget": _summary(load_budget, ["vertical_load_reserve", "combined_tug_load_reserve", "prelift_total_pad_normal_n", "prelift_palm_support_n"]),
        "lift_sweep": _summary(lift_sweep, ["passed", "stage_pass"]),
        "palm_geometry": _summary(palm, ["palm_support_geometry", "palm_only_negative_control"]),
        "joint_semantics": _summary(joint_semantics, ["joint_model", "anthropomorphic_claim_allowed"]),
        "artifact_hashes": artifact_hashes,
        "observation_firewall": "PASS" if not source_issues else "FAIL",
        "validator_scope": "Phase 2A-R3 tactile centering pilot gate; full 16-seed randomized gate intentionally deferred",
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
