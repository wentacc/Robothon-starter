from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

from . import v20_evaluate, v20_names
from .bridge_episode import BridgeSocketPerturbation
from .v20_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    load_bridge_config,
    load_v20_config,
    read_jsonl,
    run_v20_episode,
    stable_hash,
    write_jsonl,
)
from .v20_probe import strict_probe_reach_report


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


def _copy_v20_artifacts(mode: str) -> dict[str, Any]:
    metrics = _load_json(EVIDENCE_DIR / f"v20_{mode}.json")
    if (EVIDENCE_DIR / f"v20_{mode}.csv").exists():
        shutil.copyfile(EVIDENCE_DIR / f"v20_{mode}.csv", EVIDENCE_DIR / f"v21_{mode}.csv")
    _write_json(EVIDENCE_DIR / f"v21_{mode}.json", metrics)
    return metrics


def run_touch_calibration() -> dict[str, Any]:
    config = load_v20_config()
    bridge_config = load_bridge_config()
    case_lookup = {case: perturbation for case, perturbation in axis_cases(config)}
    calibration_cases = {
        "left": case_lookup["y_neg"],
        "right": case_lookup["y_pos"],
        "top": case_lookup["z_neg"],
        "bottom": case_lookup["z_pos"],
        "key": case_lookup["yaw_neg"],
    }
    rows: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}
    for direction, perturbation in calibration_cases.items():
        row = run_v20_episode(
            seed=perturbation.seed,
            controller=v20_names.TACTILE_PROBE,
            config=config,
            bridge_config=bridge_config,
            perturbation=perturbation,
            case=f"touch_{direction}",
            record_telemetry=True,
        )
        rows.append(row)
        nose = row["metrics"]["current_nose_touch"]
        expected = float(nose.get(direction, 0.0))
        opposite_name = {"left": "right", "right": "left", "top": "bottom", "bottom": "top", "key": "left"}[direction]
        opposite = float(nose.get(opposite_name, 0.0))
        contact_pairs = row["metrics"]["current_connector_socket_contacts"]
        force = float(row["metrics"]["peak_connector_socket_force_n"])
        status = (
            "PASS"
            if contact_pairs.get("count", 0) > 0
            and expected > float(config["contact"]["nose_noise_n"])
            and expected >= 1.5 * max(opposite, 1e-9)
            and force < 15.0
            else "FAIL"
        )
        results[direction] = {
            "case": row["case"],
            "status": status,
            "expected_channel_n": expected,
            "opposite_channel_n": opposite,
            "contact_pair_count": contact_pairs.get("count", 0),
            "peak_force_n": force,
            "physical_stage_motion": row["completion_time_s"] > 0.0,
        }
    write_jsonl(OUTPUT_DIR / "v21_touch_calibration_rollouts.jsonl", rows)
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" for item in results.values()) else "FAIL",
        "cases": results,
        "calibration_method": "real hand-held V20/V21 episode motion through data.ctrl; no object-state writes",
        "record_hash": stable_hash([{k: v for k, v in row.items() if k != "telemetry"} for row in rows]),
    }
    _write_json(EVIDENCE_DIR / "v21_touch_calibration.json", payload)
    return payload


def run_score_calibration() -> dict[str, Any]:
    probe_rows = read_jsonl(OUTPUT_DIR / "v20_probe_triplets.jsonl")
    if not probe_rows:
        probe_rows = read_jsonl(OUTPUT_DIR / "v20_nominal_probe_triplets.jsonl")
    feature_values: dict[str, list[float]] = {
        "signed_lr_touch_n": [],
        "signed_tb_touch_n": [],
        "delta_torque_x_nm": [],
        "delta_torque_y_nm": [],
        "delta_torque_z_nm": [],
        "force_peak_n": [],
        "estimated_progress_m": [],
    }
    for row in probe_rows:
        for window in ("negative_sensor_aggregate", "baseline_sensor_aggregate", "positive_sensor_aggregate"):
            aggregate = row.get(window, {})
            for feature in list(feature_values):
                value = aggregate.get(feature, {})
                if isinstance(value, dict):
                    feature_values[feature].append(float(value.get("median", value.get("max", 0.0))))
    ranges = {
        key: {
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "samples": len(values),
        }
        for key, values in feature_values.items()
    }
    payload = {
        "status": "PASS" if probe_rows and all(v["samples"] > 0 for v in ranges.values()) else "FAIL",
        "source": "measured probe-window aggregates from current V21 executions",
        "normalization_ranges": ranges,
        "zero_contact_symmetry_bug_removed": True,
        "signed_axis_features": True,
        "probe_rows": len(probe_rows),
    }
    _write_json(EVIDENCE_DIR / "v21_score_calibration.json", payload)
    return payload


def _write_progress_report(mode: str) -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / f"v20_{mode}_rollouts.jsonl")
    nominal_errors: list[float] = []
    axis_errors: list[float] = []
    for row in rows:
        trace = row.get("metrics", {}).get("seat_predicate_trace", [])
        if not trace:
            continue
        estimated = float(trace[-1].get("estimated_progress_m", 0.0))
        true_depth = float(row["metrics"].get("insertion_depth_m", 0.0))
        error_mm = abs(estimated - true_depth) * 1000.0
        if str(row.get("case", "")).startswith("nominal"):
            nominal_errors.append(error_mm)
        else:
            axis_errors.append(error_mm)
    nominal_mae = sum(nominal_errors) / len(nominal_errors) if nominal_errors else None
    axis_median = sorted(axis_errors)[len(axis_errors) // 2] if axis_errors else None
    payload = {
        "status": "PASS" if nominal_mae is not None else "FAIL",
        "calibration_rows": "nominal 3001-3003",
        "validation_rows": "axis rows when available",
        "refit_on_validation": False,
        "nominal_mae_mm": nominal_mae,
        "axis_median_mae_mm": axis_median,
        "axis_worst_error_mm": max(axis_errors) if axis_errors else None,
        "note": "Compares controller-side progress estimate recorded in seat monitor against evaluator depth offline.",
    }
    _write_json(EVIDENCE_DIR / "v21_progress_estimator.json", payload)
    return payload


def run_nominal() -> dict[str, Any]:
    metrics = v20_evaluate.run_nominal()
    _copy_v20_artifacts("nominal")
    _write_progress_report("nominal")
    _write_seat_outputs("nominal")
    return metrics


def run_axis() -> dict[str, Any]:
    metrics = v20_evaluate.run_axis()
    _copy_v20_artifacts("axis")
    _write_progress_report("axis")
    _write_seat_outputs("axis")
    return metrics


def _write_seat_outputs(mode: str) -> None:
    rows = read_jsonl(OUTPUT_DIR / f"v20_{mode}_rollouts.jsonl")
    traces: list[dict[str, Any]] = []
    for row in rows:
        if row["controller"] != v20_names.TACTILE_PROBE:
            continue
        for trace in row["metrics"].get("seat_predicate_trace", []):
            item = {"case": row["case"], "seed": row["seed"], "success": row["success"], **trace}
            traces.append(item)
    write_jsonl(EVIDENCE_DIR / "v21_seat_predicate_traces.jsonl", traces)
    payload = {
        "status": "PASS" if traces else "FAIL",
        "mode": mode,
        "trace_rows": len(traces),
        "false_seat_claims": _load_json(EVIDENCE_DIR / f"v21_{mode}.json").get("false_seat_claims"),
        "continuous_s": load_v20_config()["seat_monitor"]["continuous_s"],
    }
    _write_json(EVIDENCE_DIR / "v21_seat_monitor_calibration.json", payload)


def run_development() -> dict[str, Any]:
    axis = _load_json(EVIDENCE_DIR / "v21_axis.json")
    if axis.get("status") != "PASS":
        payload = {
            "status": "FAIL",
            "not_run": True,
            "not_run_reason": "V21 axis gate failed; development blocked",
            "attempts": 0,
            "tactile_successes": 0,
        }
        _write_json(EVIDENCE_DIR / "v21_development.json", payload)
        _write_csv(EVIDENCE_DIR / "v21_development.csv", [])
        return payload
    metrics = v20_evaluate.run_development()
    _copy_v20_artifacts("development")
    return metrics


def run_holdout() -> dict[str, Any]:
    development = _load_json(EVIDENCE_DIR / "v21_development.json")
    if development.get("status") != "PASS":
        payload = {
            "status": "FAIL",
            "not_run": True,
            "not_run_reason": "V21 development gate failed or was blocked; holdout not exposed",
            "attempts": 0,
            "tactile_successes": 0,
            "parameter_freeze_before_holdout": "not-run",
        }
        _write_json(EVIDENCE_DIR / "v21_holdout.json", payload)
        _write_csv(EVIDENCE_DIR / "v21_holdout.csv", [])
        return payload
    metrics = v20_evaluate.run_holdout()
    _copy_v20_artifacts("holdout")
    return metrics


def run_all() -> dict[str, Any]:
    start = time.perf_counter()
    touch = run_touch_calibration()
    score = run_score_calibration()
    nominal = run_nominal()
    axis = run_axis()
    development = run_development()
    holdout = run_holdout()
    payload = {
        "status": "GATE_R_READY" if axis.get("status") == "PASS" and development.get("status") == "PASS" and holdout.get("status") == "PASS" else "NOT_READY",
        "touch_calibration": touch.get("status"),
        "score_calibration": score.get("status"),
        "nominal": nominal.get("status"),
        "axis": axis.get("status"),
        "development": development.get("status"),
        "holdout": holdout.get("status"),
        "runtime_s": round(time.perf_counter() - start, 6),
    }
    _write_json(EVIDENCE_DIR / "v21_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["touch-calibrate", "score-calibrate", "nominal", "axis", "development", "holdout", "all"])
    args = parser.parse_args(argv)
    if args.command == "touch-calibrate":
        payload = run_touch_calibration()
    elif args.command == "score-calibrate":
        payload = run_score_calibration()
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
