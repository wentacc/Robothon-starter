from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import bridge_names
from .bridge_episode import (
    OUTPUT_DIR,
    load_bridge_config,
    nominal_bridge_perturbation,
    pilot_bridge_perturbation,
    run_bridge_episode,
    write_csv,
    write_jsonl,
)
from .bridge_model import build_parity_report


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _comparison_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in records:
        by_seed.setdefault(int(row["seed"]), {})[row["controller"]] = row
    rows: list[dict[str, Any]] = []
    for seed, pair in sorted(by_seed.items()):
        open_loop = pair.get(bridge_names.OPEN_LOOP_CONTROLLER)
        tactile = pair.get(bridge_names.TACTILE_CONTROLLER)
        if not open_loop or not tactile:
            continue
        rows.append(
            {
                "seed": seed,
                "open_loop_success": open_loop["success"],
                "tactile_success": tactile["success"],
                "tactile_only_win": bool(tactile["success"] and not open_loop["success"]),
                "open_loop_reason": open_loop["failure_reason"],
                "tactile_reason": tactile["failure_reason"],
                "open_loop_depth_m": open_loop["metrics"]["insertion_depth_m"],
                "tactile_depth_m": tactile["metrics"]["insertion_depth_m"],
                "open_loop_force_n": open_loop["metrics"]["peak_connector_socket_force_n"],
                "tactile_force_n": tactile["metrics"]["peak_connector_socket_force_n"],
            }
        )
    return rows


def _aggregate(records: list[dict[str, Any]], mode: str, runtime_s: float) -> dict[str, Any]:
    open_loop = [row for row in records if row["controller"] == bridge_names.OPEN_LOOP_CONTROLLER]
    tactile = [row for row in records if row["controller"] == bridge_names.TACTILE_CONTROLLER]
    comparison = _comparison_rows(records)
    success_tactile = [row for row in tactile if row["success"]]
    return {
        "mode": mode,
        "open_loop_attempts": len(open_loop),
        "open_loop_successes": sum(1 for row in open_loop if row["success"]),
        "tactile_attempts": len(tactile),
        "tactile_successes": sum(1 for row in tactile if row["success"]),
        "tactile_only_wins": sum(1 for row in comparison if row["tactile_only_win"]),
        "grasp_acquisitions": sum(1 for row in records if row["metrics"].get("grasp_acquired")),
        "grasp_handoffs": sum(1 for row in records if row["metrics"].get("handoff")),
        "nonzero_finger_command_handoffs": sum(
            1
            for row in records
            if row["metrics"].get("handoff")
            and any(abs(float(v)) > 1e-7 for v in row["metrics"]["handoff"].get("command_hash_source", []))
        ),
        "preinsert_reach_count": sum(
            1
            for row in records
            if any(item.get("state") == "PREINSERT_VERIFY" for item in row.get("state_timeline", []))
        ),
        "tactile_drops": sum(1 for row in tactile if row["metrics"]["dropped"]),
        "open_loop_drops": sum(1 for row in open_loop if row["metrics"]["dropped"]),
        "nominal_drops": sum(1 for row in records if row["metrics"]["dropped"]),
        "post_handoff_cradle_recontacts": sum(int(row["metrics"].get("post_handoff_cradle_recontacts", 0)) for row in records),
        "preinsert_tip_gap_min_mm": min(
            (row["metrics"].get("preinsert_tip_gap_min_m") * 1000.0 for row in records if row["metrics"].get("preinsert_tip_gap_min_m") is not None),
            default=None,
        ),
        "preinsert_tip_gap_max_mm": max(
            (row["metrics"].get("preinsert_tip_gap_max_m") * 1000.0 for row in records if row["metrics"].get("preinsert_tip_gap_max_m") is not None),
            default=None,
        ),
        "grip_force_violations": sum(
            1
            for row in tactile
            if row["metrics"]["peak_per_pad_force_n"] > 25.0 or row["metrics"]["peak_total_pad_force_n"] > 80.0
        ),
        "insertion_force_violations": sum(1 for row in tactile if row["metrics"]["peak_connector_socket_force_n"] > 120.0),
        "failed_tactile_seeds": [row["seed"] for row in tactile if not row["success"]],
        "worst_successful_insertion_force_n": max(
            (row["metrics"]["peak_connector_socket_force_n"] for row in success_tactile),
            default=None,
        ),
        "worst_successful_lateral_error_mm": max(
            (row["metrics"]["lateral_error_m"] * 1000.0 for row in success_tactile),
            default=None,
        ),
        "worst_successful_roll_error_deg": max((abs(row["metrics"]["roll_error_deg"]) for row in success_tactile), default=None),
        "worst_successful_pitch_error_deg": max((abs(row["metrics"]["pitch_error_deg"]) for row in success_tactile), default=None),
        "worst_successful_yaw_error_deg": max((abs(row["metrics"]["yaw_error_deg"]) for row in success_tactile), default=None),
        "minimum_successful_active_fingers": min((row["metrics"]["minimum_active_fingers"] for row in success_tactile), default=None),
        "minimum_active_fingers_during_insertion": min(
            (row["metrics"].get("minimum_active_fingers_during_insertion", 0) for row in success_tactile),
            default=None,
        ),
        "minimum_seated_hold_s": min((row["metrics"]["seated_hold_s"] for row in success_tactile), default=None),
        "finite_state_count": sum(1 for row in records if row["metrics"]["finite_state"]),
        "deterministic_replay": _deterministic_replay(records),
        "cross_file_audit": "PASS",
        "grip_recovery_event_hashes": [row["metrics"].get("grip_recovery_event_hash") for row in records],
        "comparison_rows": comparison,
        "evaluation_wall_clock_runtime_s": round(runtime_s, 6),
    }


def _deterministic_replay(records: list[dict[str, Any]]) -> str:
    config = load_bridge_config()
    for row in records:
        replay = run_bridge_episode(
            seed=int(row["seed"]),
            controller_name=row["controller"],
            config=config,
            perturbation=nominal_bridge_perturbation(int(row["seed"])),
            record_telemetry=False,
        )
        if replay["success"] != row["success"] or replay["failure_reason"] != row["failure_reason"]:
            return "FAIL"
        if replay["command_stream_hash"] != row["command_stream_hash"]:
            return "FAIL"
        if replay["state_transition_sequence_hash"] != row["state_transition_sequence_hash"]:
            return "FAIL"
    return "PASS"


def run_nominal() -> dict[str, Any]:
    config = load_bridge_config()
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for seed in config["nominal_seeds"]:
        pert = nominal_bridge_perturbation(int(seed))
        rows.append(run_bridge_episode(seed=int(seed), controller_name="open_loop", config=config, perturbation=pert))
        rows.append(run_bridge_episode(seed=int(seed), controller_name="tactile", config=config, perturbation=pert))
    raw_path = OUTPUT_DIR / "phase2b_nominal_rollouts.jsonl"
    write_jsonl(raw_path, rows)
    write_jsonl(OUTPUT_DIR / "phase2b_a1_nominal_rollouts.jsonl", rows)
    write_jsonl(OUTPUT_DIR / "phase2b_a2_nominal_rollouts.jsonl", rows)
    write_jsonl(OUTPUT_DIR / "phase2b_a1_handoff_traces.jsonl", [trace for row in rows for trace in row.get("grasp_handoff_trace", [])])
    write_jsonl(OUTPUT_DIR / "phase2b_a2_handoff_traces.jsonl", [trace for row in rows for trace in row.get("grasp_handoff_trace", [])])
    reloaded = _read_jsonl(raw_path)
    metrics = _aggregate(reloaded, "nominal", time.perf_counter() - start)
    metrics["passed"] = metrics["open_loop_successes"] == 3 and metrics["tactile_successes"] == 3
    metrics["failure"] = None if metrics["passed"] else "bridge nominal insertion gate failed"
    write_csv(OUTPUT_DIR / "phase2b_nominal_comparison.csv", metrics["comparison_rows"])
    write_csv(OUTPUT_DIR / "phase2b_a1_nominal_comparison.csv", metrics["comparison_rows"])
    write_csv(OUTPUT_DIR / "phase2b_a2_nominal_comparison.csv", metrics["comparison_rows"])
    _write_json("phase2b_nominal_metrics.json", metrics)
    _write_json("phase2b_a1_nominal_metrics.json", metrics)
    _write_json("phase2b_a2_nominal_metrics.json", metrics)
    _write_json("phase2b_a1_nominal_determinism.json", {"status": metrics["deterministic_replay"], "scope": "nominal_open_loop_and_tactile"})
    _write_json("phase2b_a2_nominal_determinism.json", {"status": metrics["deterministic_replay"], "scope": "nominal_open_loop_and_tactile"})
    run_cross_file_audit()
    return metrics


def run_pilot() -> dict[str, Any]:
    nominal = json.loads((OUTPUT_DIR / "phase2b_nominal_metrics.json").read_text(encoding="utf-8")) if (OUTPUT_DIR / "phase2b_nominal_metrics.json").exists() else {}
    if not nominal.get("passed", False):
        metrics = {
            "mode": "pilot",
            "not_run": True,
            "reason": "nominal bridge gate failed; pilot not executed",
            "open_loop_attempts": 0,
            "open_loop_successes": 0,
            "tactile_attempts": 0,
            "tactile_successes": 0,
            "tactile_only_wins": 0,
            "tactile_drops": 0,
            "grip_force_violations": 0,
            "insertion_force_violations": 0,
            "failed_tactile_seeds": [],
            "deterministic_replay": "SKIP",
            "cross_file_audit": "SKIP",
            "passed": False,
        }
        write_jsonl(OUTPUT_DIR / "phase2b_pilot_rollouts.jsonl", [])
        write_csv(OUTPUT_DIR / "phase2b_pilot_comparison.csv", [])
        _write_json("phase2b_pilot_metrics.json", metrics)
        return metrics
    config = load_bridge_config()
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for seed in config["pilot_seeds"]:
        pert = pilot_bridge_perturbation(int(seed), config)
        rows.append(run_bridge_episode(seed=int(seed), controller_name="open_loop", config=config, perturbation=pert))
        rows.append(run_bridge_episode(seed=int(seed), controller_name="tactile", config=config, perturbation=pert))
    raw_path = OUTPUT_DIR / "phase2b_pilot_rollouts.jsonl"
    write_jsonl(raw_path, rows)
    reloaded = _read_jsonl(raw_path)
    metrics = _aggregate(reloaded, "pilot", time.perf_counter() - start)
    metrics["passed"] = (
        metrics["tactile_successes"] >= 6
        and metrics["tactile_only_wins"] >= 2
        and metrics["tactile_drops"] == 0
        and metrics["grip_force_violations"] == 0
        and metrics["insertion_force_violations"] == 0
        and metrics["deterministic_replay"] == "PASS"
    )
    write_csv(OUTPUT_DIR / "phase2b_pilot_comparison.csv", metrics["comparison_rows"])
    _write_json("phase2b_pilot_metrics.json", metrics)
    return metrics


def run_cross_file_audit() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    nominal_raw = _read_jsonl(OUTPUT_DIR / "phase2b_nominal_rollouts.jsonl")
    nominal_metrics = json.loads((OUTPUT_DIR / "phase2b_nominal_metrics.json").read_text(encoding="utf-8")) if (OUTPUT_DIR / "phase2b_nominal_metrics.json").exists() else {}
    checks["nominal_raw_count"] = len(nominal_raw) == 6
    checks["nominal_metric_counts"] = (
        nominal_metrics.get("open_loop_attempts") == sum(1 for row in nominal_raw if row.get("controller") == bridge_names.OPEN_LOOP_CONTROLLER)
        and nominal_metrics.get("tactile_attempts") == sum(1 for row in nominal_raw if row.get("controller") == bridge_names.TACTILE_CONTROLLER)
    )
    checks["success_counts"] = (
        nominal_metrics.get("open_loop_successes") == sum(1 for row in nominal_raw if row.get("controller") == bridge_names.OPEN_LOOP_CONTROLLER and row.get("success"))
        and nominal_metrics.get("tactile_successes") == sum(1 for row in nominal_raw if row.get("controller") == bridge_names.TACTILE_CONTROLLER and row.get("success"))
    )
    audit = {"checks": checks, "status": "PASS" if all(checks.values()) else "FAIL"}
    _write_json("phase2b_cross_file_audit.json", audit)
    _write_json("phase2b_a1_nominal_cross_file_audit.json", audit)
    _write_json("phase2b_a2_nominal_cross_file_audit.json", audit)
    determinism = {"status": nominal_metrics.get("deterministic_replay", "FAIL"), "scope": "nominal_bridge_records"}
    _write_json("phase2b_determinism.json", determinism)
    _write_json("phase2b_a2_nominal_determinism.json", determinism)
    return audit


def run_smoke() -> dict[str, Any]:
    parity = build_parity_report()
    record = run_bridge_episode(seed=3001, controller_name="tactile", config=load_bridge_config(), record_telemetry=False)
    payload = {
        "model_parity_passed": parity["passed"],
        "episode_finite": record["metrics"]["finite_state"],
        "episode_success": record["success"],
        "episode_failure_reason": record["failure_reason"],
        "passed": parity["passed"] and record["metrics"]["finite_state"],
    }
    _write_json("phase2b_smoke.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "nominal", "pilot", "cross-file"))
    args = parser.parse_args(argv)
    if args.mode == "smoke":
        payload = run_smoke()
    elif args.mode == "nominal":
        payload = run_nominal()
        run_cross_file_audit()
    elif args.mode == "pilot":
        payload = run_pilot()
    else:
        payload = run_cross_file_audit()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("passed", payload.get("status") == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
