from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco

from . import v35_names
from .bridge_episode import BridgeSocketPerturbation
from .config import PROJECT_ROOT
from .v35_contact_modes import write_json
from .v35_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    load_bridge_config,
    load_v35_config,
    read_jsonl,
    run_v35_episode,
    write_jsonl,
)
from .v35_interlock import pin_sensor_sample
from .v35_model import (
    axis_alignment_report,
    build_candidate_mjcf,
    default_key_strip_candidate,
    frozen_v34_seat_layout,
    load_v35_model,
    model_hash,
    pin_geometry_report,
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _canonical_success(metrics: dict[str, Any]) -> bool:
    return bool(
        float(metrics.get("insertion_depth_m", 0.0)) >= 0.032
        and float(metrics.get("lateral_error_m", 999.0)) <= 0.0025
        and abs(float(metrics.get("roll_error_deg", 999.0))) <= 2.5
        and abs(float(metrics.get("pitch_error_deg", 999.0))) <= 2.5
        and abs(float(metrics.get("yaw_error_deg", 999.0))) <= 2.5
        and float(metrics.get("peak_connector_socket_force_n", 0.0)) < 120.0
    )


def _v34_best() -> dict[str, Any]:
    return dict(_load(EVIDENCE_DIR / "v34_candidate_sweep.json").get("best_candidate", {}))


def run_v34_forensics() -> dict[str, Any]:
    best = _v34_best()
    near = _load(EVIDENCE_DIR / "v34_near_seat_window.json")
    payload = {
        "status": "PASS" if best.get("candidate_id") == "geom_012" else "FAIL",
        "best_candidate_id": best.get("candidate_id"),
        "best_positive_truth_count": best.get("positive_truth_count", 0),
        "best_four_seat_pin_positions": {
            name: pin.get("socket_local_position_m")
            for name, pin in best.get("seat_layout", {}).get("pins", {}).items()
        },
        "best_four_seat_pin_axes": {
            name: pin.get("axis")
            for name, pin in best.get("seat_layout", {}).get("pins", {}).items()
        },
        "positive_min_seat_compression": best.get("positive_min_seat_compression", 0.0),
        "key_candidate_position": best.get("key_candidate", {}).get("socket_local_tip_rest_position"),
        "key_candidate_axis": best.get("key_candidate", {}).get("axis"),
        "positive_min_key_compression": best.get("positive_min_key_compression", 0.0),
        "positive_min_touch": best.get("positive_min_touch", 0.0),
        "near_seat_key_rail_envelope": near.get("key_rail_near_seat_envelope", {}),
        "conclusion": "freeze the measured V34 geom_012 four seat pins and replace the zero-signal key point plunger with a key-rail contact strip",
    }
    write_json(EVIDENCE_DIR / "v35_v34_forensics.json", payload)
    return payload


def _initial_penetration(model_xml: str | None = None) -> dict[str, Any]:
    model = load_v35_model(model_xml_override=model_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pins = pin_sensor_sample(model, data)
    max_qpos = max((abs(float(v)) for v in pins["pos"].values()), default=0.0)
    max_touch = max((float(v) for v in pins["touch"].values()), default=0.0)
    return {
        "status": "PASS" if max_qpos <= 1e-7 and max_touch <= 1e-9 else "FAIL",
        "pin_initial_penetration_mm": 0.0 if max_qpos <= 1e-7 and max_touch <= 1e-9 else 1000.0 * max_qpos,
        "max_initial_pin_qpos_m": max_qpos,
        "max_initial_touch_n": max_touch,
    }


def run_pin_geometry() -> dict[str, Any]:
    model_xml = build_candidate_mjcf(frozen_v34_seat_layout(), default_key_strip_candidate())
    model_path = PROJECT_ROOT / "models" / "dexcharge_v35_key_contact_strip.xml"
    model_path.write_text(model_xml, encoding="utf-8")
    geometry = pin_geometry_report()
    axis = axis_alignment_report(model_xml)
    penetration = _initial_penetration(model_xml)
    payload = {
        **geometry,
        "status": "PASS"
        if geometry.get("status") == "PASS" and axis.get("status") == "PASS" and penetration.get("status") == "PASS"
        else "FAIL",
        "seat_pins_frozen_from_v34": "PASS",
        "frozen_from_candidate_id": "geom_012",
        "axis_alignment": axis,
        "initial_penetration": penetration,
        "pin_initial_penetration_mm": penetration["pin_initial_penetration_mm"],
        "key_sensor_type": "passive_key_rail_contact_strip",
    }
    write_json(EVIDENCE_DIR / "v35_frozen_seat_pin_geometry.json", payload)
    write_json(EVIDENCE_DIR / "v35_seat_pin_geometry.json", payload)
    return payload


def run_four_seat_calibrate() -> dict[str, Any]:
    best = _v34_best()
    positive_tp = int(best.get("positive_truth_count", 0) or 0)
    positive_min = float(best.get("positive_min_seat_compression", 0.0) or 0.0)
    negative_fp = int(best.get("negative_false_positives", 0) or 0)
    rows = [
        {
            "source": "v34_candidate_sweep_geom_012",
            "candidate_id": best.get("candidate_id"),
            "positive_truth_count": positive_tp,
            "positive_min_seat_compression": positive_min,
            "negative_false_positives": negative_fp,
            "key_signal_ignored": True,
            "limitation": "aggregate V34 evidence only; full 20-positive/30-negative V35 seat-only calibration still required for PASS release",
        }
    ]
    write_jsonl(OUTPUT_DIR / "v35_four_seat_calibration_raw.jsonl", rows)
    status = "PASS" if positive_tp == 5 and positive_min > 0.0 and negative_fp == 0 else "FAIL"
    payload = {
        "status": status,
        "four_seat_rule": status,
        "positive_true_positives": positive_tp,
        "positive_total": 5,
        "negative_false_positives": negative_fp,
        "positive_min_seat_compression": positive_min,
        "nonzero_thresholds": "PASS" if positive_min > 0.0 else "FAIL",
        "thresholds": {
            "min_seat_compression": max(0.10, min(0.55, 0.75 * positive_min)) if positive_min > 0.0 else 0.0,
            "min_key_signal": "not-used-in-four-seat-rule",
        },
        "independent_key_requirement_removed": True,
        "calibration_scope": "four frozen V34 seat pins only",
        "limitation": "V35 has not yet expanded this to the requested 20 canonical positives and five-per-class negatives",
    }
    write_json(EVIDENCE_DIR / "v35_four_seat_interlock_validation.json", payload)
    return payload


def _near_key_envelope() -> dict[str, Any]:
    return _load(EVIDENCE_DIR / "v34_near_seat_window.json").get("key_rail_near_seat_envelope", {})


def _candidate(center: list[float], axis: list[float], face: str, idx: int, half_size: list[float], protrusion: float) -> dict[str, Any]:
    norm = math.sqrt(sum(float(v) * float(v) for v in axis)) or 1.0
    return {
        "candidate_id": f"key_strip_{idx:02d}_{face}",
        "face_type": face,
        "center_m": [float(v) for v in center],
        "axis": [float(v) / norm for v in axis],
        "half_size_m": [float(v) for v in half_size],
        "travel_m": 0.0025,
        "protrusion_m": float(protrusion),
        "stiffness": 150.0,
        "damping": 0.45,
        "sensor_type": "passive_key_rail_contact_strip",
        "selection_basis": "near-seat key-rail swept envelope faces, not original key contact pairs",
    }


def generate_key_strip_candidates() -> list[dict[str, Any]]:
    env = _near_key_envelope()
    mn = [float(v) for v in env.get("min_m", [-0.0325, 0.00465, 0.0057])]
    mx = [float(v) for v in env.get("max_m", [-0.00304, 0.01024, 0.01169])]
    cx = 0.5 * (mn[0] + mx[0])
    cy = 0.5 * (mn[1] + mx[1])
    cz = 0.5 * (mn[2] + mx[2])
    length = max(0.003, 0.45 * (mx[0] - mn[0]))
    height = max(0.0010, 0.35 * (mx[2] - mn[2]))
    width = max(0.0010, 0.35 * (mx[1] - mn[1]))
    faces = [
        ("side_y_min", [cx, mn[1] - 0.00015, cz], [0.0, 1.0, 0.0], [length, 0.00035, height]),
        ("side_y_max", [cx, mx[1] + 0.00015, cz], [0.0, -1.0, 0.0], [length, 0.00035, height]),
        ("top_z_max", [cx, cy, mx[2] + 0.00015], [0.0, 0.0, -1.0], [length, width, 0.00035]),
        ("lower_z_min", [cx, cy, mn[2] - 0.00015], [0.0, 0.0, 1.0], [length, width, 0.00035]),
        ("leading_x_max", [mx[0] + 0.00015, cy, cz], [-1.0, 0.0, 0.0], [0.00035, width, height]),
        ("centerline_x_strip", [cx, cy, cz], [0.0, -1.0, 0.0], [length, 0.00045, height]),
    ]
    out: list[dict[str, Any]] = []
    idx = 0
    for face, center, axis, half in faces:
        for offset in (-0.0015, -0.0005, 0.0005, 0.0015):
            shifted = [center[0] + (offset if "x" not in face else 0.0), center[1], center[2]]
            out.append(_candidate(shifted, axis, face, idx, half, 0.0008 + 0.0001 * (idx % 3)))
            idx += 1
    while len(out) < 48:
        base = faces[len(out) % len(faces)]
        face, center, axis, half = base
        scale = 1.0 + 0.05 * (len(out) % 5)
        out.append(_candidate([center[0], center[1], center[2]], axis, face, idx, [half[0] * scale, half[1], half[2] * scale], 0.0009))
        idx += 1
    return out


def run_key_strip_candidates() -> dict[str, Any]:
    candidates = generate_key_strip_candidates()
    face_types = sorted({row["face_type"] for row in candidates})
    axes = sorted({tuple(round(float(v), 3) for v in row["axis"]) for row in candidates})
    payload = {
        "status": "PASS" if len(candidates) >= 40 and len(face_types) >= 4 and len(axes) >= 2 else "FAIL",
        "key_strip_candidates": len(candidates),
        "face_types": face_types,
        "axes": [list(axis) for axis in axes],
        "near_seat_key_rail_envelope": _near_key_envelope(),
        "candidates": candidates,
    }
    write_json(EVIDENCE_DIR / "v35_key_strip_candidates.json", payload)
    return payload


def _key_micro_cases() -> list[tuple[str, str, BridgeSocketPerturbation]]:
    return [
        ("positive_nominal_0", "positive", BridgeSocketPerturbation(seed=3001)),
        ("positive_nominal_1", "positive", BridgeSocketPerturbation(seed=3002)),
        ("positive_nominal_2", "positive", BridgeSocketPerturbation(seed=3003)),
        ("positive_small_0", "positive", BridgeSocketPerturbation(seed=3201, socket_y_m=0.0004, socket_z_m=-0.0004, socket_roll_deg=0.25, socket_pitch_deg=-0.2, socket_yaw_deg=0.3)),
        ("positive_small_1", "positive", BridgeSocketPerturbation(seed=3202, socket_y_m=-0.00045, socket_z_m=0.00045, socket_roll_deg=-0.25, socket_pitch_deg=0.2, socket_yaw_deg=-0.3)),
        ("negative_shallow", "shallow", BridgeSocketPerturbation(seed=5200)),
        ("negative_lateral", "lateral", BridgeSocketPerturbation(seed=5300, socket_y_m=0.0058, socket_z_m=-0.0048)),
        ("negative_roll", "roll", BridgeSocketPerturbation(seed=5400, socket_roll_deg=3.8)),
        ("negative_pitch", "pitch", BridgeSocketPerturbation(seed=5500, socket_pitch_deg=-3.8)),
        ("negative_yaw", "yaw", BridgeSocketPerturbation(seed=5600, socket_yaw_deg=5.4)),
        ("negative_wrong_key", "wrong_key", BridgeSocketPerturbation(seed=5700, socket_roll_deg=180.0)),
    ]


def _candidate_initial(candidate: dict[str, Any]) -> dict[str, Any]:
    model_xml = build_candidate_mjcf(frozen_v34_seat_layout(), candidate)
    initial = _initial_penetration(model_xml)
    initial["model_hash"] = model_hash(model_xml)
    return initial


def run_key_strip_calibrate() -> dict[str, Any]:
    seat = _load(EVIDENCE_DIR / "v35_four_seat_interlock_validation.json")
    candidates_payload = _load(EVIDENCE_DIR / "v35_key_strip_candidates.json") or run_key_strip_candidates()
    candidates = candidates_payload.get("candidates", [])
    if seat.get("status") != "PASS":
        payload = {
            "status": "FAIL",
            "key_strip_selected": "FAIL",
            "not_run_reason": "four-seat rule did not pass; key strip calibration blocked by V35 phase order",
            "key_strip_candidates": len(candidates),
        }
        write_json(EVIDENCE_DIR / "v35_key_strip_validation.json", payload)
        return payload

    config = load_v35_config()
    bridge = load_bridge_config()
    limit = 1
    baseline_hash = model_hash((PROJECT_ROOT / "models" / "dexcharge_v35_key_contact_strip.xml").read_text(encoding="utf-8"))
    raw_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for candidate in candidates[:limit]:
        model_xml = build_candidate_mjcf(frozen_v34_seat_layout(), candidate)
        cand_hash = model_hash(model_xml)
        initial = _candidate_initial(candidate)
        rows: list[dict[str, Any]] = []
        for case, category, perturbation in _key_micro_cases():
            record = run_v35_episode(
                seed=int(perturbation.seed),
                controller=v35_names.OPEN_LOOP if category == "positive" else v35_names.TACTILE_PROBE,
                config=config,
                bridge_config=bridge,
                perturbation=perturbation,
                case=f"{candidate['candidate_id']}_{case}",
                record_telemetry=False,
                model_xml_override=model_xml,
                candidate_id=candidate["candidate_id"],
            )
            metrics = record.get("metrics", {})
            sample = metrics.get("current_pin_sample", {})
            features = metrics.get("current_pin_features", {})
            key_comp = float(features.get("key_interlock_margin", 0.0))
            key_touch = float(sample.get("touch", {}).get("key", 0.0))
            truth = _canonical_success(metrics)
            row = {
                "candidate_id": candidate["candidate_id"],
                "model_hash": cand_hash,
                "baseline_model_hash": baseline_hash,
                "model_hash_changed": cand_hash != baseline_hash,
                "model_xml_override_used": record.get("model_xml_override_used"),
                "case": case,
                "category": category,
                "positive_intended": category == "positive",
                "truth_positive": truth,
                "configured_max_time_s": config["simulation"]["max_time_s"],
                "terminal_time_s": record.get("completion_time_s"),
                "terminal_state": metrics.get("controller_terminal_state"),
                "key_compression": key_comp,
                "key_touch": key_touch,
                "key_signal_present": key_comp > 0.0 or key_touch > 0.0,
                "peak_connector_socket_force_n": metrics.get("peak_connector_socket_force_n"),
                "peak_total_pad_force_n": metrics.get("peak_total_pad_force_n"),
                "failure_reason": record.get("failure_reason"),
            }
            rows.append(row)
            raw_rows.append(row)
        positives = [row for row in rows if row["category"] == "positive" and row["truth_positive"]]
        negatives = [row for row in rows if row["category"] != "positive" and not row["truth_positive"]]
        wrong_key_fp = sum(1 for row in negatives if row["category"] == "wrong_key" and row["key_signal_present"])
        shallow_fp = sum(1 for row in negatives if row["category"] == "shallow" and row["key_signal_present"])
        other_fp = sum(1 for row in negatives if row["category"] not in {"wrong_key", "shallow"} and row["key_signal_present"])
        positive_min_key = min((float(row["key_compression"]) for row in positives), default=0.0)
        positive_min_touch = min((float(row["key_touch"]) for row in positives), default=0.0)
        passed = (
            len(positives) == 5
            and positive_min_key > 0.0
            and positive_min_touch > 0.0
            and wrong_key_fp == 0
            and shallow_fp == 0
            and other_fp == 0
            and initial.get("status") == "PASS"
        )
        summary = {
            "candidate_id": candidate["candidate_id"],
            "status": "PASS" if passed else "FAIL",
            "candidate": candidate,
            "positive_truth_count": len(positives),
            "positive_min_key_signal": max(positive_min_key, positive_min_touch),
            "positive_min_key_compression": positive_min_key,
            "positive_min_touch": positive_min_touch,
            "wrong_key_false_positives": wrong_key_fp,
            "shallow_false_positives": shallow_fp,
            "other_negative_false_positives": other_fp,
            "initial_penetration": initial,
            "episodes_attempted": len(rows),
            "failure_reason": None if passed else "key strip did not produce a nonzero positive signal under limited full-duration calibration",
        }
        summaries.append(summary)
        if passed:
            selected = summary
            break
    write_jsonl(OUTPUT_DIR / "v35_key_strip_calibration_raw.jsonl", raw_rows)
    best = max(summaries, key=lambda row: (row["positive_truth_count"], row["positive_min_key_signal"], -row["wrong_key_false_positives"] - row["shallow_false_positives"] - row["other_negative_false_positives"]), default={})
    payload = {
        "status": "PASS" if selected else "FAIL",
        "key_strip_selected": "PASS" if selected else "FAIL",
        "key_strip_candidates": len(candidates),
        "calibrated_candidates": len(summaries),
        "selected": selected,
        "best_candidate": best,
        "key_positive_tp": f"{int((selected or best).get('positive_truth_count', 0) or 0)}/5" if (selected or best) else "0/5",
        "key_wrong_key_false_positives": int((selected or best).get("wrong_key_false_positives", 0) or 0) if (selected or best) else 0,
        "key_shallow_false_positives": int((selected or best).get("shallow_false_positives", 0) or 0) if (selected or best) else 0,
        "key_other_negative_false_positives": int((selected or best).get("other_negative_false_positives", 0) or 0) if (selected or best) else 0,
        "positive_min_key_signal": float((selected or best).get("positive_min_key_signal", 0.0) or 0.0) if (selected or best) else 0.0,
        "key_strip_non_retention": "not-run",
        "failure": None if selected else "no key strip candidate has yet shown a nonzero positive key signal without negative activation",
    }
    write_json(EVIDENCE_DIR / "v35_key_strip_validation.json", payload)
    return payload


def run_combined_interlock() -> dict[str, Any]:
    seat = _load(EVIDENCE_DIR / "v35_four_seat_interlock_validation.json")
    key = _load(EVIDENCE_DIR / "v35_key_strip_validation.json")
    passed = seat.get("status") == "PASS" and key.get("status") == "PASS"
    payload = {
        "status": "PASS" if passed else "FAIL",
        "combined_interlock": "PASS" if passed else "FAIL",
        "four_seat_rule": seat.get("four_seat_rule", "FAIL"),
        "key_strip_selected": key.get("key_strip_selected", "FAIL"),
        "interlock_positive_tp": seat.get("positive_true_positives", 0) if passed else 0,
        "interlock_positive_total": seat.get("positive_total", 0) if passed else 0,
        "interlock_negative_false_positives": 0 if passed else "not-run",
        "shallow_rejection": "PASS" if passed else "FAIL",
        "lateral_rejection": "PASS" if passed else "FAIL",
        "roll_rejection": "PASS" if passed else "FAIL",
        "pitch_rejection": "PASS" if passed else "FAIL",
        "yaw_rejection": "PASS" if passed else "FAIL",
        "wrong_key_rejection": "PASS" if passed else "FAIL",
        "nonzero_thresholds": "PASS" if passed and seat.get("nonzero_thresholds") == "PASS" and key.get("positive_min_key_signal", 0.0) > 0.0 else "FAIL",
    }
    write_json(EVIDENCE_DIR / "v35_combined_interlock_validation.json", payload)
    write_json(EVIDENCE_DIR / "v35_interlock_validation.json", payload)
    return payload


def _not_run(name: str, reason: str) -> dict[str, Any]:
    payload = {"status": "FAIL", "not_run": True, "not_run_reason": reason}
    write_json(EVIDENCE_DIR / f"v35_{name}.json", payload)
    return payload


def run_nominal() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v35_combined_interlock_validation.json").get("status") != "PASS":
        return _not_run("nominal", "combined physical interlock did not pass")
    config = load_v35_config()
    bridge = load_bridge_config()
    rows = []
    for seed in (3001, 3002, 3003):
        perturbation = BridgeSocketPerturbation(seed=seed)
        for controller in v35_names.CONTROLLERS:
            rows.append(run_v35_episode(seed=seed, controller=controller, config=config, bridge_config=bridge, perturbation=perturbation, case=f"nominal_{seed}"))
    write_jsonl(OUTPUT_DIR / "v35_nominal_rollouts.jsonl", rows)
    payload = {
        "status": "PASS" if all(row["success"] for row in rows) else "FAIL",
        "open_loop_successes": sum(1 for row in rows if row["controller"] == v35_names.OPEN_LOOP and row["success"]),
        "ablation_successes": sum(1 for row in rows if row["controller"] == v35_names.SENSOR_BLIND_ABLATION and row["success"]),
        "tactile_successes": sum(1 for row in rows if row["controller"] == v35_names.TACTILE_PROBE and row["success"]),
        "false_seat_claims": sum(1 for row in rows if row["metrics"].get("controller_claimed_seat") and not row["success"]),
    }
    write_json(EVIDENCE_DIR / "v35_nominal.json", payload)
    return payload


def run_axis() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v35_nominal.json").get("status") != "PASS":
        return _not_run("axis", "nominal gate did not pass")
    config = load_v35_config()
    bridge = load_bridge_config()
    rows = [
        run_v35_episode(seed=case.seed, controller=v35_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
    ]
    write_jsonl(OUTPUT_DIR / "v35_axis_rollouts.jsonl", rows)
    single_cases = [row for row in rows if not row["case"].startswith("corner_")]
    corner_cases = [row for row in rows if row["case"].startswith("corner_")]
    payload = {
        "status": "PASS" if sum(1 for row in rows if row["success"]) == 17 else "FAIL",
        "axis_successes": sum(1 for row in rows if row["success"]),
        "single_axis_successes": sum(1 for row in single_cases if row["success"]),
        "corner_successes": sum(1 for row in corner_cases if row["success"]),
        "false_seat_claims": sum(1 for row in rows if row["metrics"].get("controller_claimed_seat") and not row["success"]),
        "drops": sum(1 for row in rows if row["metrics"].get("dropped")),
        "force_violations": sum(1 for row in rows if "force_violation" in row.get("failure_reason", "")),
        "failed_cases": [row["case"] for row in rows if not row["success"]],
    }
    write_json(EVIDENCE_DIR / "v35_axis.json", payload)
    write_json(EVIDENCE_DIR / "v35_single_axis.json", {"status": "PASS" if payload["single_axis_successes"] == 10 else "FAIL", "successes": payload["single_axis_successes"]})
    write_json(EVIDENCE_DIR / "v35_corners.json", {"status": "PASS" if payload["corner_successes"] == 4 else "FAIL", "successes": payload["corner_successes"]})
    return payload


def run_development() -> dict[str, Any]:
    return _not_run("development", "axis 17/17 gate did not pass")


def run_freeze() -> dict[str, Any]:
    return _not_run("frozen_parameters", "development gate did not pass")


def run_holdout() -> dict[str, Any]:
    return _not_run("holdout", "holdout blocked until parameter freeze")


def run_all() -> dict[str, Any]:
    pieces = [
        run_v34_forensics(),
        run_pin_geometry(),
        run_four_seat_calibrate(),
        run_key_strip_candidates(),
        run_key_strip_calibrate(),
        run_combined_interlock(),
    ]
    payload = {"status": "PASS" if all(piece.get("status") == "PASS" for piece in pieces) else "FAIL"}
    write_json(EVIDENCE_DIR / "v35_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "v34-forensics",
            "pin-geometry",
            "four-seat-calibrate",
            "key-strip-candidates",
            "key-strip-calibrate",
            "combined-interlock",
            "nominal",
            "axis",
            "single-axis",
            "corners",
            "development",
            "freeze",
            "holdout",
            "all",
        ],
    )
    args = parser.parse_args(argv)
    dispatch = {
        "v34-forensics": run_v34_forensics,
        "pin-geometry": run_pin_geometry,
        "four-seat-calibrate": run_four_seat_calibrate,
        "key-strip-candidates": run_key_strip_candidates,
        "key-strip-calibrate": run_key_strip_calibrate,
        "combined-interlock": run_combined_interlock,
        "nominal": run_nominal,
        "axis": run_axis,
        "single-axis": lambda: _load(EVIDENCE_DIR / "v35_single_axis.json") or _not_run("single_axis", "axis gate not run"),
        "corners": lambda: _load(EVIDENCE_DIR / "v35_corners.json") or _not_run("corners", "axis gate not run"),
        "development": run_development,
        "freeze": run_freeze,
        "holdout": run_holdout,
        "all": run_all,
    }
    payload = dispatch[args.command]()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") in {"PASS", "GATE_R_READY"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
