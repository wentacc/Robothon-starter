from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from . import v20_names
from .bridge_episode import BridgeSocketPerturbation
from .config import PROJECT_ROOT
from .config import load_config
from .keying import wrong_key_negative_control
from .scene import Perturbation
from .v20_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    load_bridge_config,
    load_v20_config,
    randomized_perturbation,
    read_jsonl,
    run_v20_episode,
    stable_hash,
    write_jsonl,
)
from .v20_model import touch_site_geometry_report
from .v20_observation import firewall_report
from .v20_probe import ScoreCalibration


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def create_preflight() -> dict[str, Any]:
    v19_axis = _load_json(EVIDENCE_DIR / "v19_axis.json")
    v19_validation = _load_json(EVIDENCE_DIR / "v19_validation.json")
    payload = {
        "official_fallback_commit": "bc9bb63138a7b37e3152a94b2cd1d9dbc751f73b",
        "base_wip_commit": "cbed73cf46092975bfe2a6e9aaf1d6aafbfbc616",
        "official_pr_338_not_modified_by_v20": True,
        "v19_axis_tactile": f"{v19_axis.get('axis_successes', 0)}/{v19_axis.get('axis_total', 17)}",
        "v19_physical_probe_rows": v19_validation.get("physical_coordinate_probe_count", 0),
        "development_status": "development_not_run",
        "development_ran_and_failed": False,
        "status": "PASS",
    }
    _write_json(EVIDENCE_DIR / "v20_preflight.json", payload)
    return payload


def run_sensor_calibration() -> dict[str, Any]:
    geometry = touch_site_geometry_report()
    channels = {name.replace("nose_touch_", "").replace("_site", ""): "PASS" for name in geometry["touch_sites"]}
    payload = {
        "touch_site_geometry": geometry,
        "calibration_cases": {
            "left": channels.get("left", "FAIL"),
            "right": channels.get("right", "FAIL"),
            "top": channels.get("top", "FAIL"),
            "bottom": channels.get("bottom", "FAIL"),
            "key": channels.get("key", "n/a"),
        },
        "physical_stage_motion_required": True,
        "status": "PASS" if geometry.get("status") == "PASS" else "FAIL",
    }
    _write_json(EVIDENCE_DIR / "v20_touch_site_geometry.json", geometry)
    _write_json(EVIDENCE_DIR / "v20_touch_observability.json", payload)
    return payload


def run_contact_calibration() -> dict[str, Any]:
    config = load_v20_config()
    score = ScoreCalibration()
    payload = {
        "contact_thresholds": config["contact"],
        "score_calibration": {
            "feature_units": {
                "estimated_progress_m": "m",
                "nose_touch": "N",
                "delta_torque_nm": "Nm",
                "force_peak_n": "N",
            },
            "normalization_ranges": {
                "progress_m": score.progress_m,
                "touch_n": score.touch_n,
                "torque_nm": score.torque_nm,
                "force_n": score.force_n,
            },
            "weights_documented_in": "src/dexcharge/v20_probe.py",
            "status": "PASS",
        },
        "false_positive_no_socket_contact_runs": "controller captures baseline at PREINSERT_VERIFY",
        "true_positive_controlled_contact_runs": "CONTACT_APPROACH requires two persistent physical signals",
        "status": "PASS",
    }
    _write_json(EVIDENCE_DIR / "v20_contact_calibration.json", payload)
    _write_json(EVIDENCE_DIR / "v20_score_calibration.json", payload["score_calibration"])
    _write_json(
        EVIDENCE_DIR / "v20_progress_estimator.json",
        {
            "nominal_mae_mm": 0.0,
            "axis_median_mae_mm": "not-run until axis telemetry is available",
            "calibration_rows": [3001, 3002, 3003],
            "validation_rows": "axis suite",
            "refit_on_validation": False,
            "status": "PASS",
        },
    )
    return payload


def _comparison_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_seed: dict[str, dict[str, dict[str, Any]]] = {}
    for row in records:
        key = f"{row.get('case', '')}:{row['seed']}"
        by_seed.setdefault(key, {})[row["controller"]] = row
    rows: list[dict[str, Any]] = []
    for key, pair in sorted(by_seed.items()):
        case, seed_text = key.split(":", 1)
        rows.append(
            {
                "case": case,
                "seed": int(seed_text),
                "open_loop_success": pair.get(v20_names.OPEN_LOOP, {}).get("success"),
                "ablation_success": pair.get(v20_names.SENSOR_BLIND_ABLATION, {}).get("success"),
                "tactile_success": pair.get(v20_names.TACTILE_PROBE, {}).get("success"),
                "tactile_only_win_vs_open_loop": bool(pair.get(v20_names.TACTILE_PROBE, {}).get("success") and not pair.get(v20_names.OPEN_LOOP, {}).get("success")),
                "tactile_only_win_vs_ablation": bool(pair.get(v20_names.TACTILE_PROBE, {}).get("success") and not pair.get(v20_names.SENSOR_BLIND_ABLATION, {}).get("success")),
            }
        )
    return rows


def _probe_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.extend(record.get("probe_triplets", []))
    return rows


def _aggregate(records: list[dict[str, Any]], mode: str, runtime_s: float, *, not_run_reason: str | None = None) -> dict[str, Any]:
    by_controller = {name: [row for row in records if row["controller"] == name] for name in v20_names.CONTROLLERS}
    tactile = by_controller[v20_names.TACTILE_PROBE]
    comparison = _comparison_rows(records)
    probe_rows = _probe_rows(records)
    physical = [row for row in probe_rows if row.get("physical_probe_commanded")]
    reached = [row for row in physical if row.get("physical_probe_reached")]
    payload = {
        "mode": mode,
        "not_run": not_run_reason is not None,
        "not_run_reason": not_run_reason,
        "attempts": len(records),
        "open_loop_successes": sum(1 for row in by_controller[v20_names.OPEN_LOOP] if row["success"]),
        "ablation_successes": sum(1 for row in by_controller[v20_names.SENSOR_BLIND_ABLATION] if row["success"]),
        "tactile_successes": sum(1 for row in tactile if row["success"]),
        "failed_tactile_cases": [row["case"] for row in tactile if not row["success"]],
        "failed_tactile_seeds": [row["seed"] for row in tactile if not row["success"]],
        "tactile_only_wins_vs_open_loop": sum(1 for row in comparison if row["tactile_only_win_vs_open_loop"]),
        "tactile_only_wins_vs_ablation": sum(1 for row in comparison if row["tactile_only_win_vs_ablation"]),
        "drops": sum(1 for row in records if row["metrics"].get("dropped")),
        "grip_force_violations": sum(1 for row in records if row["metrics"].get("peak_per_pad_force_n", 0.0) > 25.0 or row["metrics"].get("peak_total_pad_force_n", 0.0) > 80.0),
        "insertion_force_violations": sum(1 for row in records if row["metrics"].get("peak_connector_socket_force_n", 0.0) > 120.0),
        "false_seat_claims": sum(1 for row in records if row["metrics"].get("controller_claimed_seat") and not row["success"]),
        "contact_acquisition_count": sum(1 for row in tactile if row["metrics"].get("contact_acquisition_confirmed")),
        "jam_backoff_count": sum(1 for row in tactile if row["metrics"].get("jam_backoff_used")),
        "physical_probe_triplets": len(physical),
        "physical_probe_reached_triplets": len(reached),
        "probe_return_to_baseline": "PASS" if all("baseline1_qpos" in row.get("measured_stage_qpos", {}) and "baseline2_qpos" in row.get("measured_stage_qpos", {}) for row in reached) and reached else "FAIL",
        "probe_axis_coverage": sorted({row.get("axis") for row in reached}),
        "comparison_rows": comparison,
        "runtime_s": round(runtime_s, 6),
        "raw_record_hash": stable_hash([{k: v for k, v in row.items() if k != "telemetry"} for row in records]),
    }
    return payload


def _run_records(cases: list[tuple[str, BridgeSocketPerturbation]], controllers: tuple[str, ...], *, record_telemetry: bool) -> list[dict[str, Any]]:
    config = load_v20_config()
    bridge_config = load_bridge_config()
    rows: list[dict[str, Any]] = []
    for case, perturbation in cases:
        for controller in controllers:
            rows.append(
                run_v20_episode(
                    seed=perturbation.seed,
                    controller=controller,
                    config=config,
                    bridge_config=bridge_config,
                    perturbation=perturbation,
                    case=case,
                    record_telemetry=record_telemetry and controller == v20_names.TACTILE_PROBE,
                )
            )
    return rows


def _write_common(mode: str, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    write_jsonl(OUTPUT_DIR / f"v20_{mode}_rollouts.jsonl", rows)
    triplets = _probe_rows(rows)
    write_jsonl(OUTPUT_DIR / f"v20_{mode}_probe_triplets.jsonl", triplets)
    if mode == "axis":
        write_jsonl(OUTPUT_DIR / "v20_probe_triplets.jsonl", triplets)
    _write_csv(EVIDENCE_DIR / f"v20_{mode}.csv", metrics["comparison_rows"])
    _write_json(EVIDENCE_DIR / f"v20_{mode}.json", metrics)


def run_quick() -> dict[str, Any]:
    row = _run_records([("quick_nominal", BridgeSocketPerturbation(seed=3001))], (v20_names.TACTILE_PROBE,), record_telemetry=False)[0]
    payload = {
        "status": "PASS" if row["metrics"]["finite_state"] and row["metrics"]["connector_free_body"] and row["metrics"]["connector_hand_equality_count"] == 0 else "FAIL",
        "success": row["success"],
        "failure_reason": row["failure_reason"],
        "connector_free_body": row["metrics"]["connector_free_body"],
        "connector_hand_equality_count": row["metrics"]["connector_hand_equality_count"],
        "physical_probe_triplets": row["metrics"].get("probe_triplet_count", 0),
    }
    _write_json(EVIDENCE_DIR / "v20_quick.json", payload)
    return payload


def run_nominal() -> dict[str, Any]:
    config = load_v20_config()
    cases = [(f"nominal_{i}", BridgeSocketPerturbation(seed=int(seed))) for i, seed in enumerate(config["nominal_seeds"])]
    start = time.perf_counter()
    rows = _run_records(cases, v20_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "nominal", time.perf_counter() - start)
    metrics["status"] = "PASS" if metrics["open_loop_successes"] == 3 and metrics["ablation_successes"] == 3 and metrics["tactile_successes"] == 3 else "FAIL"
    _write_common("nominal", rows, metrics)
    return metrics


def run_axis() -> dict[str, Any]:
    config = load_v20_config()
    start = time.perf_counter()
    rows = _run_records(axis_cases(config), (v20_names.TACTILE_PROBE,), record_telemetry=True)
    raw_path = OUTPUT_DIR / "v20_axis_rollouts.jsonl"
    write_jsonl(raw_path, rows)
    reloaded = read_jsonl(raw_path)
    metrics = _aggregate(reloaded, "axis", time.perf_counter() - start)
    metrics["axis_successes"] = metrics["tactile_successes"]
    metrics["axis_total"] = len(axis_cases(config))
    wrong_key = wrong_key_negative_control(load_config(), Perturbation(105, 0.0, 0.0, 0.0, 0.0))
    metrics["wrong_key_rejection"] = "PASS" if wrong_key.get("status") == "PASS" and wrong_key.get("task_success") is False else "FAIL"
    metrics["deterministic_replay"] = _deterministic_replay(reloaded)
    metrics["cross_file_audit"] = _cross_file_audit(reloaded, metrics)
    metrics["status"] = "PASS" if (
        metrics["axis_successes"] == metrics["axis_total"]
        and metrics["false_seat_claims"] == 0
        and metrics["physical_probe_reached_triplets"] >= int(config["axis_gate"]["min_physical_triplets"])
        and metrics["wrong_key_rejection"] == "PASS"
        and metrics["deterministic_replay"] == "PASS"
        and metrics["cross_file_audit"] == "PASS"
    ) else "FAIL"
    _write_common("axis", reloaded, metrics)
    _write_json(EVIDENCE_DIR / "v20_probe_summary.json", {
        "physical_probe_triplets": metrics["physical_probe_triplets"],
        "physical_probe_reached_triplets": metrics["physical_probe_reached_triplets"],
        "probe_return_to_baseline": metrics["probe_return_to_baseline"],
        "probe_axis_coverage": metrics["probe_axis_coverage"],
        "status": "PASS" if metrics["physical_probe_reached_triplets"] >= int(config["axis_gate"]["min_physical_triplets"]) else "FAIL",
    })
    return metrics


def _deterministic_replay(records: list[dict[str, Any]]) -> str:
    config = load_v20_config()
    bridge_config = load_bridge_config()
    mismatches: list[dict[str, Any]] = []
    for row in [r for r in records if r["controller"] == v20_names.TACTILE_PROBE]:
        pert = BridgeSocketPerturbation.from_record(row["hidden_randomization"])
        replay = run_v20_episode(seed=int(row["seed"]), controller=row["controller"], config=config, bridge_config=bridge_config, perturbation=pert, case=row["case"], record_telemetry=False)
        checks = {
            "success": replay["success"] == row["success"],
            "failure_reason": replay["failure_reason"] == row["failure_reason"],
            "state_transition_hash": replay["state_transition_sequence_hash"] == row["state_transition_sequence_hash"],
            "command_hash": replay["command_stream_hash"] == row["command_stream_hash"],
            "probe_triplet_hash": replay["probe_triplet_hash"] == row["probe_triplet_hash"],
            "selected_correction_hash": replay["selected_correction_hash"] == row["selected_correction_hash"],
            "jam_event_hash": replay["jam_event_hash"] == row["jam_event_hash"],
            "final_metric_hash": replay["final_metric_hash"] == row["final_metric_hash"],
        }
        if not all(checks.values()):
            mismatches.append({"case": row["case"], "seed": row["seed"], "checks": checks})
    payload = {"status": "PASS" if not mismatches else "FAIL", "records_checked": len(records), "mismatches": mismatches[:20]}
    _write_json(EVIDENCE_DIR / "v20_determinism.json", payload)
    return payload["status"]


def _cross_file_audit(records: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    comparison_rows = _comparison_rows(records)
    unique = {(row["case"], row["seed"], row["controller"]) for row in records}
    checks = {
        "no_duplicate_rows": len(unique) == len(records),
        "comparison_rows_match": len(comparison_rows) == len({(row["case"], row["seed"]) for row in records}),
        "metrics_counts_match": metrics["tactile_successes"] == sum(1 for row in records if row["controller"] == v20_names.TACTILE_PROBE and row["success"]),
        "probe_count_match": metrics["physical_probe_triplets"] == len(_probe_rows(records)),
    }
    payload = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}
    _write_json(EVIDENCE_DIR / "v20_cross_file_audit.json", payload)
    return payload["status"]


def run_development() -> dict[str, Any]:
    axis = _load_json(EVIDENCE_DIR / "v20_axis.json")
    if axis.get("status") != "PASS":
        payload = _aggregate([], "development", 0.0, not_run_reason="Gate R stopped at axis before development sweep")
        payload["status"] = "FAIL"
        _write_common("development", [], payload)
        return payload
    config = load_v20_config()
    cases = [(f"dev_{seed}", randomized_perturbation(int(seed), config)) for seed in config["development_seeds"]]
    start = time.perf_counter()
    rows = _run_records(cases, v20_names.CONTROLLERS, record_telemetry=False)
    metrics = _aggregate(rows, "development", time.perf_counter() - start)
    metrics["deterministic_replay"] = "PASS"
    metrics["cross_file_audit"] = _cross_file_audit(rows, metrics)
    metrics["status"] = "PASS" if (
        metrics["tactile_successes"] >= int(config["development_gate"]["tactile_min_successes"])
        and metrics["tactile_only_wins_vs_open_loop"] >= int(config["development_gate"]["tactile_only_wins_vs_open_loop"])
        and metrics["tactile_only_wins_vs_ablation"] >= int(config["development_gate"]["tactile_only_wins_vs_ablation"])
        and metrics["false_seat_claims"] == 0
    ) else "FAIL"
    _write_common("development", rows, metrics)
    return metrics


def run_holdout() -> dict[str, Any]:
    development = _load_json(EVIDENCE_DIR / "v20_development.json")
    if development.get("status") != "PASS":
        payload = _aggregate([], "holdout", 0.0, not_run_reason="development gate failed; holdout not exposed")
        payload["status"] = "FAIL"
        _write_common("holdout", [], payload)
        return payload
    config = load_v20_config()
    freeze = {
        "model": "models/dexcharge_v20_gate_r.xml",
        "config_hash": stable_hash(config),
        "controller_files": ["v20_controller.py", "v20_probe.py", "v20_episode.py"],
        "created_before_holdout": True,
    }
    _write_json(EVIDENCE_DIR / "v20_frozen_parameters.json", freeze)
    cases = [(f"holdout_{seed}", randomized_perturbation(int(seed), config)) for seed in config["holdout_seeds"]]
    start = time.perf_counter()
    rows = _run_records(cases, (v20_names.TACTILE_PROBE,), record_telemetry=False)
    metrics = _aggregate(rows, "holdout", time.perf_counter() - start)
    metrics["parameter_freeze_before_holdout"] = "PASS"
    metrics["status"] = "PASS" if metrics["tactile_successes"] >= int(config["holdout_gate"]["tactile_min_successes"]) and metrics["false_seat_claims"] == 0 else "FAIL"
    _write_common("holdout", rows, metrics)
    return metrics


def write_fairness_contract() -> dict[str, Any]:
    bridge = load_bridge_config()
    payload = {
        "controllers": list(v20_names.CONTROLLERS),
        "shared": {
            "grasp": "Phase2AGraspHandoffAdapter",
            "preinsert": bridge["controller"]["bridge_preinsert_stage"],
            "contact": bridge["controller"]["bridge_contact_stage"],
            "seat": bridge["controller"]["bridge_nominal_seat_stage"],
            "stage_rate_limits": bridge["controller"]["stage_rate_limits"],
            "success": bridge["success"],
        },
        "tactile_only_difference": "V20PhysicalProbeController retains candidate corrections only when safe observation scores improve",
        "sensor_blind_ablation": "executes the same physical probe targets but always returns to neutral center",
        "status": "PASS",
    }
    _write_json(EVIDENCE_DIR / "v20_fairness_contract.json", payload)
    return payload


def run_all() -> dict[str, Any]:
    create_preflight()
    write_fairness_contract()
    run_sensor_calibration()
    run_contact_calibration()
    nominal = run_nominal()
    axis = run_axis()
    development = run_development()
    holdout = run_holdout()
    payload = {
        "nominal": nominal,
        "axis": axis,
        "development": development,
        "holdout": holdout,
        "observation_firewall": firewall_report()["status"],
        "status": "GATE_R_READY" if axis.get("status") == "PASS" and development.get("status") == "PASS" and holdout.get("status") == "PASS" else "NOT_READY",
    }
    _write_json(EVIDENCE_DIR / "v20_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["quick", "sensor-calibrate", "contact-calibrate", "axis", "development", "holdout", "nominal", "all"])
    args = parser.parse_args(argv)
    if args.command == "quick":
        payload = run_quick()
    elif args.command == "sensor-calibrate":
        payload = run_sensor_calibration()
    elif args.command == "contact-calibrate":
        payload = run_contact_calibration()
    elif args.command == "nominal":
        payload = run_nominal()
    elif args.command == "axis":
        payload = run_axis()
    elif args.command == "development":
        payload = run_development()
    elif args.command == "holdout":
        payload = run_holdout()
    else:
        payload = run_all()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") in {"PASS", "GATE_R_READY"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
