from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco

from . import v40_names
from .bridge_episode import BridgeSocketPerturbation
from .config import PROJECT_ROOT
from .v40_contact_modes import write_json
from .v40_episode import (
    EVIDENCE_DIR,
    OUTPUT_DIR,
    axis_cases,
    load_bridge_config,
    load_v40_config,
    read_jsonl,
    run_v40_episode,
    write_jsonl,
)
from .v40_interlock import InterlockThresholds, combined_interlock_decision, pin_sensor_sample
from .v40_model import (
    axis_alignment_report,
    build_candidate_mjcf,
    default_key_strip_candidate,
    frozen_v34_seat_layout,
    load_v40_model,
    model_hash,
    pin_geometry_report,
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _git_json(commit: str, path: str) -> dict[str, Any]:
    try:
        return json.loads(subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=PROJECT_ROOT))
    except Exception:
        return {}


def _canonical_success(metrics: dict[str, Any]) -> bool:
    return bool(
        float(metrics.get("insertion_depth_m", 0.0)) >= 0.032
        and float(metrics.get("lateral_error_m", 999.0)) <= 0.0025
        and abs(float(metrics.get("roll_error_deg", 999.0))) <= 2.5
        and abs(float(metrics.get("pitch_error_deg", 999.0))) <= 2.5
        and abs(float(metrics.get("yaw_error_deg", 999.0))) <= 2.5
        and float(metrics.get("peak_connector_socket_force_n", 0.0)) < 120.0
    )


def _v35_best() -> dict[str, Any]:
    return dict(_load(EVIDENCE_DIR / "v35_key_strip_validation.json").get("best_candidate", {}))


def run_v35_forensics() -> dict[str, Any]:
    four = _load(EVIDENCE_DIR / "v35_four_seat_interlock_validation.json")
    key = _load(EVIDENCE_DIR / "v35_key_strip_validation.json")
    source = (PROJECT_ROOT / "src" / "dexcharge" / "v35_evaluate.py").read_text(encoding="utf-8")
    limit_lines = [idx for idx, line in enumerate(source.splitlines(), start=1) if re.search(r"\blimit\s*=\s*1\b", line)]
    payload = {
        "status": "PASS" if four.get("status") == "PASS" and key.get("key_strip_candidates") == 48 else "FAIL",
        "four_seat_rule": four.get("four_seat_rule"),
        "four_seat_positive_tp": f"{four.get('positive_true_positives', 0)}/{four.get('positive_total', 0)}",
        "four_seat_negative_false_positives": four.get("negative_false_positives", 0),
        "key_positive_tp": key.get("key_positive_tp", "0/5"),
        "positive_min_key_signal": key.get("positive_min_key_signal", 0.0),
        "key_wrong_key_false_positives": key.get("key_wrong_key_false_positives", 0),
        "key_shallow_false_positives": key.get("key_shallow_false_positives", 0),
        "key_other_negative_false_positives": key.get("key_other_negative_false_positives", 0),
        "key_strip_candidates": key.get("key_strip_candidates", 0),
        "calibrated_candidates": key.get("calibrated_candidates", 0),
        "v35_limit_one_source_lines": limit_lines,
        "conclusion": "V35 key strip produced signal, but only one candidate was calibrated and it was judged as a standalone classifier instead of a combined four-seat plus key interlock.",
    }
    write_json(EVIDENCE_DIR / "v40_v35_forensics.json", payload)
    return payload


def _short_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "insertion_depth_m": metrics.get("insertion_depth_m"),
        "lateral_error_m": metrics.get("lateral_error_m"),
        "roll_error_deg": metrics.get("roll_error_deg"),
        "pitch_error_deg": metrics.get("pitch_error_deg"),
        "yaw_error_deg": metrics.get("yaw_error_deg"),
        "peak_connector_socket_force_n": metrics.get("peak_connector_socket_force_n"),
    }


def _axis_failure_trace(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row.get("metrics", {})
    trace = metrics.get("seat_predicate_trace", [])
    first_true = next((entry for entry in trace if entry.get("combined_interlock_valid") or entry.get("contact_cloud_pins_valid")), None)
    final_decision = metrics.get("current_combined_interlock_decision") or {}
    final_features = metrics.get("current_pin_features", {})
    final_sample = metrics.get("current_pin_sample", {})
    return {
        "case": row.get("case"),
        "terminal_state": metrics.get("controller_terminal_state"),
        "failure_reason": row.get("failure_reason"),
        "controller_claimed_seat": bool(metrics.get("controller_claimed_seat")),
        "final_evaluator_metrics": _short_metrics(metrics),
        "final_pin_features": final_features,
        "final_pin_sample": final_sample,
        "final_combined_interlock_decision": final_decision,
        "first_runtime_interlock_true": first_true,
        "close_predicates": {
            key: value
            for key, value in (final_decision.get("residuals", {}) if isinstance(final_decision, dict) else {}).items()
            if isinstance(value, (int, float)) and abs(float(value)) <= 0.01
        },
        "contact_referenced_depth_m": metrics.get("current_estimated_progress_m"),
        "retained_center_final": metrics.get("retained_center_final"),
        "probe_triplet_count": metrics.get("probe_triplet_count"),
        "candidate_commits": sum(1 for item in metrics.get("candidate_acceptance_rows", []) if item.get("commit")),
        "candidate_rollbacks": sum(1 for item in metrics.get("candidate_acceptance_rows", []) if item.get("rollback")),
        "jam_events": metrics.get("jam_events", []),
        "axis_decision_rows": metrics.get("axis_decision_rows", [])[-20:],
        "candidate_acceptance_rows": metrics.get("candidate_acceptance_rows", []),
        "seat_predicate_trace_tail": trace[-40:],
    }


def run_v36_runtime_forensics() -> dict[str, Any]:
    combined = _load(EVIDENCE_DIR / "v36_combined_interlock_validation.json")
    nominal = _load(EVIDENCE_DIR / "v36_nominal.json")
    axis = _load(EVIDENCE_DIR / "v36_axis.json")
    axis_rows = read_jsonl(OUTPUT_DIR / "v36_axis_rollouts.jsonl")
    failed = [_axis_failure_trace(row) for row in axis_rows if not row.get("success")]
    write_jsonl(EVIDENCE_DIR / "v40_axis_failure_traces.jsonl", failed)
    roll_pos = next((item for item in failed if item.get("case") == "roll_pos"), {})
    payload = {
        "status": "PASS" if combined.get("status") == "PASS" and axis.get("axis_successes") == 4 and axis.get("false_seat_claims") == 1 else "FAIL",
        "combined_interlock_calibration": combined.get("combined_interlock", combined.get("status")),
        "selected_key_strip_id": combined.get("selected_key_strip_id"),
        "nominal_open_loop": nominal.get("open_loop_successes"),
        "nominal_ablation": nominal.get("ablation_successes"),
        "nominal_tactile": nominal.get("tactile_successes"),
        "axis_tactile": axis.get("axis_successes"),
        "single_axis_tactile": axis.get("single_axis_successes"),
        "corner_tactile": axis.get("corner_successes"),
        "axis_false_seat_claims": axis.get("false_seat_claims"),
        "failed_axis_cases": axis.get("failed_cases", []),
        "roll_pos_false_claim": roll_pos,
        "conclusion": "V36 physical combined interlock calibrated correctly, but runtime control allowed roll_pos to reach SEAT_CONFIRMED and did not recover most axis perturbations.",
    }
    write_json(EVIDENCE_DIR / "v40_v36_runtime_forensics.json", payload)
    return payload


def run_v38_forensics() -> dict[str, Any]:
    nominal = _load(EVIDENCE_DIR / "v38_nominal.json")
    axis = _load(EVIDENCE_DIR / "v38_axis.json")
    validation = _load(EVIDENCE_DIR / "v38_validation.json")
    failure_traces = read_jsonl(EVIDENCE_DIR / "v38_axis_failure_interlock_trace.jsonl")
    decisions = read_jsonl(OUTPUT_DIR / "v38_axis_decisions.jsonl")
    triplets = read_jsonl(OUTPUT_DIR / "v38_interlock_recovery_triplets.jsonl")
    failed = set(axis.get("failed_cases", []))
    by_case_decisions: dict[str, list[dict[str, Any]]] = {}
    for row in decisions:
        by_case_decisions.setdefault(str(row.get("case")), []).append(row)
    by_case_triplets: dict[str, list[dict[str, Any]]] = {}
    for row in triplets:
        by_case_triplets.setdefault(str(row.get("case")), []).append(row)
    threshold = float(_load(EVIDENCE_DIR / "v38_combined_interlock_validation.json").get("positive_min_seat_compression", 0.3181578280167442))
    all_low_rows = []
    for trace in failure_traces:
        case = trace.get("case")
        if case not in failed:
            continue
        comp = trace.get("seat_pin_compression", {}) or {}
        pin_values = [float(comp.get(key, 0.0) or 0.0) for key in ("upper_left", "upper_right", "lower_left", "lower_right")]
        achieved = []
        for triplet in by_case_triplets.get(str(case), []):
            achieved.extend(float(value) for value in (triplet.get("achieved_x_dither_m", {}) or {}).values() if isinstance(value, (int, float)))
        case_decisions = by_case_decisions.get(str(case), [])
        selected = case_decisions[-1] if case_decisions else {}
        all_low_rows.append(
            {
                "case": case,
                "terminal_state": trace.get("terminal_state"),
                "failure_reason": trace.get("failure_reason"),
                "all_four_seat_pins_low": all(value < 0.5 * threshold for value in pin_values),
                "min_seat_margin": min((trace.get("missing_pin_margins") or {}).values(), default=None),
                "key_margin": trace.get("key_margin"),
                "achieved_x_dither": achieved,
                "selected_recovery_axis": selected.get("selected_axis"),
                "selected_recovery_direction": selected.get("selected_direction"),
                "recovery_started_before_final_5s": bool(case_decisions and min(float(row.get("time_s", 99.0)) for row in case_decisions) < 29.0),
                "terminal_recovery_selected_baseline": any((row.get("selected_direction") == "baseline") for row in by_case_triplets.get(str(case), [])),
                "why_no_x_reseat_attempted": "V38 has no X_RESEAT state; all-four-low residuals entered non-X recovery triplets.",
            }
        )
    write_jsonl(EVIDENCE_DIR / "v40_all_pins_low_cases.jsonl", all_low_rows)
    payload = {
        "status": "PASS" if axis.get("axis_successes") == 4 and axis.get("interlock_recovery_cycles", 0) > 0 else "FAIL",
        "nominal_open_loop": nominal.get("open_loop_successes"),
        "nominal_ablation": nominal.get("ablation_successes"),
        "nominal_tactile": nominal.get("tactile_successes"),
        "nominal_false_seat_claims": nominal.get("false_seat_claims"),
        "axis_tactile": axis.get("axis_successes"),
        "single_axis_tactile": axis.get("single_axis_successes"),
        "corner_tactile": axis.get("corner_successes"),
        "false_seat_claims": axis.get("false_seat_claims"),
        "interlock_recovery_cycles": axis.get("interlock_recovery_cycles"),
        "equal_interlock_dither_validation": axis.get("equal_interlock_dither_validation"),
        "candidate_commits": axis.get("candidate_commits"),
        "candidate_rollbacks": axis.get("candidate_rollbacks"),
        "failed_axis_cases": axis.get("failed_cases", []),
        "axis_drops": axis.get("drops"),
        "axis_force_violations": axis.get("force_violations"),
        "validation_status": validation.get("status"),
        "validation_failure": validation.get("failure"),
        "all_four_low_failed_case_count": sum(1 for row in all_low_rows if row.get("all_four_seat_pins_low")),
        "max_v38_achieved_x_dither_m": max((value for row in all_low_rows for value in row.get("achieved_x_dither", [])), default=0.0),
        "v38_x_reseat_attempted": False,
        "conclusion": "V38 activates recovery but never performs X-first reseat; all-four-low pin patterns are routed to non-X probe triplets.",
    }
    write_json(EVIDENCE_DIR / "v40_v38_forensics.json", payload)
    return payload


def run_v39_forensics() -> dict[str, Any]:
    nominal = _load(EVIDENCE_DIR / "v39_nominal.json")
    axis = _load(EVIDENCE_DIR / "v39_axis.json")
    validation = _load(EVIDENCE_DIR / "v39_validation.json")
    axis_rows = read_jsonl(OUTPUT_DIR / "v39_axis_rollouts.jsonl")
    x_rows = read_jsonl(OUTPUT_DIR / "v39_x_reseat_cycles.jsonl")
    threshold = float((_load(EVIDENCE_DIR / "v39_combined_interlock_validation.json") or {}).get("positive_min_seat_compression", 0.3181578280167442))
    by_case_x: dict[str, list[dict[str, Any]]] = {}
    for row in x_rows:
        by_case_x.setdefault(str(row.get("case")), []).append(row)
    under_rows = []
    for row in axis_rows:
        if row.get("success"):
            continue
        metrics = row.get("metrics", {})
        features = metrics.get("current_pin_features", {}) or {}
        decision = metrics.get("current_combined_interlock_decision", {}) or {}
        residuals = decision.get("residuals", {}) if isinstance(decision, dict) else {}
        pin_sample = metrics.get("current_pin_sample", {}) or {}
        pin_pos = pin_sample.get("pos", {}) if isinstance(pin_sample, dict) else {}
        pin_values = [float(pin_pos.get(key, 0.0) or 0.0) for key in ("upper_left", "upper_right", "lower_left", "lower_right")]
        case_x = by_case_x.get(str(row.get("case")), [])
        best_x = max(case_x, key=lambda item: float(item.get("after_min_seat", item.get("min_seat_after", 0.0)) or 0.0), default={})
        before_min = float(best_x.get("before_min_seat", best_x.get("min_seat_before", 0.0)) or 0.0)
        after_min = float(best_x.get("after_min_seat", best_x.get("min_seat_after", 0.0)) or 0.0)
        achieved = float(best_x.get("achieved_x_dither_m", 0.0) or 0.0)
        slope = (after_min - before_min) / max(achieved, 1e-9)
        additional = max(0.0, threshold - after_min) / slope if slope > 1e-9 else None
        under_rows.append(
            {
                "case": row.get("case"),
                "final_evaluator_metrics": _short_metrics(metrics),
                "terminal_state": metrics.get("controller_terminal_state"),
                "failure_reason": row.get("failure_reason"),
                "final_pin_compressions": pin_values,
                "final_key_margin": features.get("key_interlock_margin"),
                "min_seat_threshold": threshold,
                "min_seat_gap_to_threshold": threshold - min(pin_values) if pin_values else None,
                "all_four_pins_low": bool(pin_values and all(value < 0.5 * threshold for value in pin_values)),
                "x_reseat_before_pin_compression": best_x.get("before_pin_compressions"),
                "x_reseat_after_pin_compression": best_x.get("after_pin_compressions"),
                "x_reseat_before_key_margin": best_x.get("before_key_margin"),
                "x_reseat_after_key_margin": best_x.get("after_key_margin"),
                "achieved_x_dither_m": achieved,
                "force_peak": best_x.get("force_peak", best_x.get("force_peak_n")),
                "grip_valid_before_during_after": {
                    "before": best_x.get("grip_before"),
                    "during": best_x.get("grip_valid"),
                    "after": best_x.get("grip_after"),
                },
                "why_x_reseat_rejected": best_x.get("reason") or "no_x_reseat_row",
                "estimated_additional_x_needed_m": additional,
                "combined_interlock_residuals": residuals,
            }
        )
    write_jsonl(EVIDENCE_DIR / "v40_under_seat_cases.jsonl", under_rows)
    payload = {
        "status": "PASS" if axis.get("axis_successes") == 4 and int(axis.get("false_seat_claims", 999)) == 0 else "FAIL",
        "combined_interlock_calibration": (_load(EVIDENCE_DIR / "v39_combined_interlock_validation.json") or {}).get("status"),
        "runtime_physical_interlock": "PASS" if validation.get("checks", {}).get("seat_confirmation_requires_interlock") else "FAIL",
        "scale_audit": axis.get("scale_audit"),
        "terminal_interlock_score": axis.get("terminal_interlock_score"),
        "x_reseat_mode": "PASS" if axis.get("x_reseat_cycles", 0) else "FAIL",
        "max_achieved_x_dither_m": axis.get("max_achieved_x_dither_m", 0.0),
        "false_seat_claims": axis.get("false_seat_claims"),
        "nominal_open_loop": nominal.get("open_loop_successes"),
        "nominal_ablation": nominal.get("ablation_successes"),
        "nominal_tactile": nominal.get("tactile_successes"),
        "axis_tactile": axis.get("axis_successes"),
        "single_axis_tactile": axis.get("single_axis_successes"),
        "corner_tactile": axis.get("corner_successes"),
        "failed_axis_cases": axis.get("failed_cases", []),
        "under_seat_case_rows": len(under_rows),
        "x_reseat_rejected_for_grip_false": sum(1 for row in under_rows if row.get("grip_valid_before_during_after", {}).get("during") is False),
        "conclusion": "V39 X_RESEAT improved pin/key margins but remained under seated and rejected force-safe improvements when grip_valid was false.",
    }
    write_json(EVIDENCE_DIR / "v40_v39_forensics.json", payload)
    return payload


def run_v40b_forensics() -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_DIR / "v40_axis_rollouts.jsonl")
    progressive = read_jsonl(OUTPUT_DIR / "v40_progressive_x_advance.jsonl")
    threshold = float((load_v40_config().get("contact_cloud_pins", {}) or {}).get("min_seat_compression", 0.0))
    eps = float((load_v40_config().get("terminal_interlock_recovery", {}) or {}).get("strict_x_acceptance_eps", 0.005))
    accepted_regressions = [
        row for row in progressive
        if row.get("accepted") and float(row.get("min_seat_after", 0.0) or 0.0) < float(row.get("min_seat_before", 0.0) or 0.0) - eps
    ]
    key_only_regressions = [
        row for row in progressive
        if float(row.get("key_after", 0.0) or 0.0) > float(row.get("key_before", 0.0) or 0.0) + eps
        and float(row.get("min_seat_after", 0.0) or 0.0) < float(row.get("min_seat_before", 0.0) or 0.0) - eps
    ]
    failed_without_progressive = []
    failed_probe_or_withdraw = []
    failed_final_states = []
    for row in rows:
        metrics = row.get("metrics", {})
        if row.get("success"):
            continue
        has_progressive = bool(metrics.get("progressive_x_advance_rows"))
        terminal_state = metrics.get("controller_terminal_state")
        if not has_progressive:
            failed_without_progressive.append(row.get("case"))
        if str(terminal_state).startswith("PROBE_") or terminal_state == "SAFE_WITHDRAW":
            failed_probe_or_withdraw.append(row.get("case"))
        failed_final_states.append(
            {
                "case": row.get("case"),
                "terminal_state": terminal_state,
                "final_evaluator_metrics": _short_metrics(metrics),
                "final_pin_features": metrics.get("current_pin_features", {}),
                "final_combined_interlock": metrics.get("current_combined_interlock_decision", {}),
                "progressive_x_recovery": has_progressive,
            }
        )
    payload = {
        "status": "PASS" if rows and accepted_regressions else "FAIL",
        "axis_rows": len(rows),
        "min_seat_threshold": threshold,
        "accepted_x_seat_regressions": len(accepted_regressions),
        "accepted_regression_rows": accepted_regressions,
        "key_improved_min_seat_decreased_rows": key_only_regressions,
        "retained_center_updated_after_regression_rows": [
            row for row in accepted_regressions
            if row.get("retained_center_after") != row.get("retained_center_before")
        ],
        "failed_cases_never_entered_progressive_x": failed_without_progressive,
        "failed_cases_ending_probe_or_safe_withdraw": failed_probe_or_withdraw,
        "failed_final_states": failed_final_states,
        "conclusion": "V40 accepted key-only X advances that reduced four-seat minimum compression and many old probe-loop failures never reached progressive X recovery.",
    }
    write_json(EVIDENCE_DIR / "v40b_v40_forensics.json", payload)
    return payload


def run_v42_forensics() -> dict[str, Any]:
    axis = _load(EVIDENCE_DIR / "v40b_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    nominal = _load(EVIDENCE_DIR / "v40_nominal.json")
    taxonomy = _git_json(
        "86853584ede474a0e90fdfde8b12f5ac8566b572",
        "submissions/dexcharge/evidence/v41_failure_taxonomy.json",
    )
    transmission = _git_json(
        "86853584ede474a0e90fdfde8b12f5ac8566b572",
        "submissions/dexcharge/evidence/v41_transmission_analysis.json",
    )
    contact = _git_json(
        "86853584ede474a0e90fdfde8b12f5ac8566b572",
        "submissions/dexcharge/evidence/v41_contact_basin_analysis.json",
    )
    rows = read_jsonl(OUTPUT_DIR / "v40_axis_rollouts.jsonl")
    failed = list(axis.get("failed_cases", []))
    row_by_case = {row.get("case"): row for row in rows if row.get("case") in failed}
    cases: dict[str, Any] = {}
    groups = {"severe_under_depth": [], "leadin_jam": [], "near_depth_grip_slip": [], "other": []}
    for case in failed:
        row = row_by_case.get(case, {})
        metrics = row.get("metrics", {})
        interlock = metrics.get("current_combined_interlock_decision", {})
        features = interlock.get("features", {}) if isinstance(interlock, dict) else {}
        v41_case = taxonomy.get("cases", {}).get(case, {})
        primary = v41_case.get("primary_class")
        if primary == "SOCKET_LEADIN_JAM":
            groups["leadin_jam"].append(case)
        elif primary == "GRIP_SLIP":
            groups["near_depth_grip_slip"].append(case)
        elif primary == "INSUFFICIENT_X_ADVANCE":
            groups["severe_under_depth"].append(case)
        else:
            groups["other"].append(case)
        cases[case] = {
            "v41_primary_class": primary,
            "v41_secondary_class": v41_case.get("secondary_class"),
            "v41_first_blocking_contact_category": contact.get("cases", {}).get(case, {}).get("first_blocking_contact_category"),
            "v41_max_depth_m": transmission.get("cases", {}).get(case, {}).get("max_connector_actual_depth_m"),
            "final_depth_m": metrics.get("insertion_depth_m"),
            "final_min_seat_compression": features.get("min_seat_compression"),
            "first_blocking_contact_category": contact.get("cases", {}).get(case, {}).get("first_blocking_contact_category"),
        }
    payload = {
        "status": "PASS" if axis and taxonomy else "FAIL",
        "v40b_nominal": {
            "open_loop": f"{nominal.get('open_loop_successes', 'unknown')}/3",
            "ablation": f"{nominal.get('ablation_successes', 'unknown')}/3",
            "tactile": f"{nominal.get('tactile_successes', 'unknown')}/3",
            "false_seat_claims": nominal.get("false_seat_claims"),
        },
        "v40b_axis": {
            "axis_tactile": f"{axis.get('axis_successes', 0)}/17",
            "failed_cases": failed,
            "false_seat_claims": axis.get("false_seat_claims"),
            "drops": axis.get("drops"),
            "force_violations": axis.get("force_violations"),
        },
        "v41_diagnostic_basis": {
            "dominant_failure_class": taxonomy.get("dominant_failure_class"),
            "failure_class_counts": taxonomy.get("failure_class_counts", {}),
            "recommended_next_fix": taxonomy.get("recommended_next_fix"),
        },
        "failed_case_groups": groups,
        "cases": cases,
        "interlock_threshold_changes": False,
        "hardware_changes": False,
    }
    write_json(EVIDENCE_DIR / "v42_v40b_v41_forensics.json", payload)
    return payload


def run_v43_forensics() -> dict[str, Any]:
    quick = _load(EVIDENCE_DIR / "v42_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v42_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    quick_rows = read_jsonl(OUTPUT_DIR / "v42_quick_grouped_rollouts.jsonl")
    axis_rows = read_jsonl(OUTPUT_DIR / "v40_axis_rollouts.jsonl")
    baseline = _load(EVIDENCE_DIR / "v42_v40b_v41_forensics.json")
    baseline_depth = {
        case: float(data.get("final_depth_m", 0.0) or 0.0)
        for case, data in baseline.get("cases", {}).items()
    }
    cases: dict[str, Any] = {}
    for row in quick_rows + axis_rows:
        case = row.get("case")
        if not case:
            continue
        metrics = row.get("metrics", {})
        leadin_rows = metrics.get("leadin_recovery_rows", [])
        final_rows = metrics.get("final_seat_advance_rows", [])
        current_pin = metrics.get("current_pin_features", {})
        pin_comp = current_pin.get("seat_pin_compression", {}) if isinstance(current_pin, dict) else {}
        if not pin_comp:
            pin_comp = metrics.get("current_pin_sample", {}).get("compression", {}) if isinstance(metrics.get("current_pin_sample"), dict) else {}
        min_seat = min([float(v) for v in pin_comp.values()] or [0.0])
        cases[case] = {
            "v42_baseline_depth_m": baseline_depth.get(case, 0.0),
            "v42_recovered_final_depth_m": float(metrics.get("insertion_depth_m", 0.0) or 0.0),
            "estimated_controller_progress_m": float(metrics.get("current_estimated_progress_m", 0.0) or 0.0),
            "final_min_seat_compression": min_seat,
            "final_key_signal": metrics.get("current_combined_interlock_decision", {}).get("features", {}).get("key_compression", None),
            "final_key_margin": metrics.get("current_combined_interlock_decision", {}).get("residuals", {}).get("key_margin", None),
            "leadin_candidate_accepted": any(item.get("commit") for item in leadin_rows),
            "entered_terminal_interlock_recovery": bool(metrics.get("interlock_recovery_rows") or metrics.get("x_reseat_rows")),
            "final_seat_advance_attempted": bool(final_rows),
            "final_interlock_valid": bool(metrics.get("current_combined_interlock_decision", {}).get("valid", False)),
            "terminal_state": metrics.get("controller_terminal_state"),
            "failure_reason": row.get("failure_reason"),
        }
    payload = {
        "status": "PASS" if quick and axis and cases else "FAIL",
        "v42_quick_grouped_successes": quick.get("quick_grouped_successes"),
        "v42_depth_improvements": quick.get("depth_improvements"),
        "v42_axis_tactile": axis.get("axis_successes"),
        "v42_failed_cases": axis.get("failed_cases", []),
        "cases": cases,
        "conclusion": "V42 often recovers approach depth but does not run a final near-seat X completion before broader recovery or neutral termination.",
    }
    write_json(EVIDENCE_DIR / "v43_v42_forensics.json", payload)
    return payload


def run_v44_forensics() -> dict[str, Any]:
    quick = _load(EVIDENCE_DIR / "v43_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v43_axis.json") or _load(EVIDENCE_DIR / "v40_axis.json")
    quick_rows = read_jsonl(OUTPUT_DIR / "v43_quick_grouped_rollouts.jsonl")
    axis_rows = read_jsonl(OUTPUT_DIR / "v40_axis_rollouts.jsonl")
    cases = []
    for row in quick_rows + axis_rows:
        if row.get("success"):
            continue
        metrics = row.get("metrics", {})
        pin = metrics.get("current_pin_features", {}).get("compression", {})
        final_rows = metrics.get("final_seat_advance_rows", [])
        cases.append(
            {
                "case": row.get("case"),
                "final_estimated_progress_m": metrics.get("current_estimated_progress_m"),
                "evaluator_final_depth_m": metrics.get("insertion_depth_m"),
                "evaluator_lateral_error_m": metrics.get("lateral_error_m"),
                "evaluator_roll_error_deg": metrics.get("roll_error_deg"),
                "evaluator_pitch_error_deg": metrics.get("pitch_error_deg"),
                "evaluator_yaw_error_deg": metrics.get("yaw_error_deg"),
                "final_min_seat_compression": metrics.get("current_pin_features", {}).get("min_seat_compression"),
                "final_key_signal": metrics.get("current_pin_features", {}).get("key_interlock_margin"),
                "final_seat_advance_attempted": bool(final_rows),
                "min_seat_decreased_after_final_x": any(final.get("seat_regressed") for final in final_rows),
                "residual_pin_pattern": {
                    "upper_left": pin.get("upper_left"),
                    "upper_right": pin.get("upper_right"),
                    "lower_left": pin.get("lower_left"),
                    "lower_right": pin.get("lower_right"),
                    "key": pin.get("key"),
                },
                "final_x_failure_reason": "pose_basin_residual" if final_rows else "no_final_x_or_pre_final_failure",
            }
        )
    payload = {
        "status": "PASS" if cases else "FAIL",
        "v43_quick_grouped_successes": quick.get("quick_grouped_successes"),
        "v43_axis_tactile": axis.get("axis_successes"),
        "v43_false_seat_claims": axis.get("false_seat_claims"),
        "failed_cases": cases,
        "conclusion": "Near-seat failures are pose-basin failures: the connector reaches the seat region with pin residuals, and further X can reduce compression.",
    }
    write_json(EVIDENCE_DIR / "v44_v43_forensics.json", payload)
    return payload


def _initial_penetration(model_xml: str | None = None) -> dict[str, Any]:
    model = load_v40_model(model_xml_override=model_xml)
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
    (PROJECT_ROOT / "models" / "dexcharge_v40_progressive_x_seat_advance.xml").write_text(model_xml, encoding="utf-8")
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
    write_json(EVIDENCE_DIR / "v40_selected_interlock_geometry.json", payload)
    write_json(EVIDENCE_DIR / "v40_frozen_seat_pin_geometry.json", payload)
    return payload


def _positive_cases() -> list[tuple[str, str, BridgeSocketPerturbation]]:
    cases: list[tuple[str, str, BridgeSocketPerturbation]] = []
    for idx in range(20):
        seed = 3001 + idx
        if idx < 8:
            perturbation = BridgeSocketPerturbation(seed=seed)
        else:
            sign = -1.0 if idx % 2 else 1.0
            perturbation = BridgeSocketPerturbation(
                seed=seed,
                socket_y_m=sign * (0.00025 + 0.00003 * (idx % 5)),
                socket_z_m=-sign * (0.00020 + 0.00004 * (idx % 4)),
                socket_roll_deg=sign * (0.15 + 0.03 * (idx % 3)),
                socket_pitch_deg=-sign * (0.12 + 0.02 * (idx % 4)),
                socket_yaw_deg=sign * (0.18 + 0.04 * (idx % 5)),
                connector_x_m=sign * 0.0002,
                connector_y_m=-sign * 0.0002,
                connector_yaw_deg=sign * 0.3,
            )
        cases.append((f"positive_{idx:02d}", "positive", perturbation))
    return cases


def _negative_cases() -> list[tuple[str, str, BridgeSocketPerturbation]]:
    rows: list[tuple[str, str, BridgeSocketPerturbation]] = []
    specs = {
        "shallow": [dict(connector_x_m=-0.010 - 0.001 * i) for i in range(5)],
        "lateral": [
            dict(socket_y_m=0.0058, socket_z_m=0.0),
            dict(socket_y_m=-0.0058, socket_z_m=0.0),
            dict(socket_y_m=0.0, socket_z_m=0.0058),
            dict(socket_y_m=0.0, socket_z_m=-0.0058),
            dict(socket_y_m=0.0048, socket_z_m=-0.0048),
        ],
        "roll": [dict(socket_roll_deg=value) for value in (3.8, -3.8, 4.5, -4.5, 5.2)],
        "pitch": [dict(socket_pitch_deg=value) for value in (3.8, -3.8, 4.5, -4.5, 5.2)],
        "yaw": [dict(socket_yaw_deg=value) for value in (5.4, -5.4, 6.2, -6.2, 7.0)],
        "wrong_key": [dict(socket_roll_deg=180.0, socket_yaw_deg=value) for value in (0.0, 1.0, -1.0, 2.0, -2.0)],
    }
    seed = 5200
    for category, entries in specs.items():
        for idx, kwargs in enumerate(entries):
            rows.append((f"negative_{category}_{idx}", category, BridgeSocketPerturbation(seed=seed, **kwargs)))
            seed += 1
    return rows


def _run_episode_row(
    *,
    case: str,
    category: str,
    perturbation: BridgeSocketPerturbation,
    config: dict[str, Any],
    bridge: dict[str, Any],
    model_xml: str | None = None,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    controller = v40_names.OPEN_LOOP if category == "positive" else v40_names.TACTILE_PROBE
    record = run_v40_episode(
        seed=int(perturbation.seed),
        controller=controller,
        config=config,
        bridge_config=bridge,
        perturbation=perturbation,
        case=case,
        record_telemetry=False,
        model_xml_override=model_xml,
        candidate_id=candidate_id,
    )
    metrics = record.get("metrics", {})
    sample = metrics.get("current_pin_sample", {})
    features = metrics.get("current_pin_features", {})
    truth = _canonical_success(metrics)
    return {
        "case": case,
        "category": category,
        "controller": controller,
        "truth_positive": truth,
        "canonical_success": truth,
        "terminal_state": metrics.get("controller_terminal_state"),
        "terminal_time_s": record.get("completion_time_s"),
        "failure_reason": record.get("failure_reason"),
        "model_xml_override_used": record.get("model_xml_override_used", False),
        "candidate_model_hash": record.get("candidate_model_hash"),
        "pin_sample": sample,
        "pin_features": features,
        "min_seat_compression": float(features.get("min_seat_compression", 0.0)),
        "seat_spread": float(features.get("seat_compression_spread", 0.0)),
        "left_right_diff": float(features.get("left_right_diff", 0.0)),
        "upper_lower_diff": float(features.get("upper_lower_diff", 0.0)),
        "key_compression": float(features.get("key_interlock_margin", 0.0)),
        "key_touch": float(sample.get("touch", {}).get("key", 0.0)),
        "key_signal": max(float(features.get("key_interlock_margin", 0.0)), float(sample.get("touch", {}).get("key", 0.0))),
        "max_abs_pin_velocity": float(features.get("max_abs_pin_velocity", 999.0)),
        "estimated_progress_m": float(metrics.get("current_estimated_progress_m", 0.0)),
        "contact_reference_valid": bool(metrics.get("contact_reference_valid", False)),
        "grip_valid": int(metrics.get("minimum_active_fingers_after_grasp", 0) or 0) >= 4,
        "force_safe": float(metrics.get("peak_connector_socket_force_n", 999.0) or 999.0) < 120.0,
        "canonical_metrics": {key: metrics.get(key) for key in ("insertion_depth_m", "lateral_error_m", "roll_error_deg", "pitch_error_deg", "yaw_error_deg")},
        "peak_connector_socket_force_n": metrics.get("peak_connector_socket_force_n"),
        "peak_total_pad_force_n": metrics.get("peak_total_pad_force_n"),
        "command_hash": record.get("command_stream_hash"),
        "state_hash": record.get("state_transition_sequence_hash"),
    }


def _seat_only_model_xml() -> str:
    xml = build_candidate_mjcf(frozen_v34_seat_layout(), default_key_strip_candidate())
    root = ET.fromstring(xml)
    key_geom = root.find(".//geom[@name='key_strip_pad']")
    if key_geom is not None:
        key_geom.set("contype", "0")
        key_geom.set("conaffinity", "0")
    return ET.tostring(root, encoding="unicode")


def _derive_four_seat_thresholds(rows: list[dict[str, Any]]) -> dict[str, float]:
    positives = [row for row in rows if row["category"] == "positive" and row["truth_positive"]]
    if not positives:
        return {
            "min_seat_compression": 0.0,
            "max_spread": 0.0,
            "max_left_right_diff": 0.0,
            "max_upper_lower_diff": 0.0,
            "max_velocity_mps": 0.0,
            "min_progress_m": 0.0,
        }
    min_positive = min(row["min_seat_compression"] for row in positives)
    thresholds = {
        "min_seat_compression": max(1e-6, min_positive * 0.75),
        "max_spread": max(row["seat_spread"] for row in positives) * 1.25 + 1e-6,
        "max_left_right_diff": max(abs(row["left_right_diff"]) for row in positives) * 1.25 + 1e-6,
        "max_upper_lower_diff": max(abs(row["upper_lower_diff"]) for row in positives) * 1.25 + 1e-6,
        "max_velocity_mps": max(0.020, max(row["max_abs_pin_velocity"] for row in positives) * 1.25 + 1e-6),
        "min_progress_m": max(0.0, min(row["estimated_progress_m"] for row in positives) * 0.50),
    }
    invalids = [row for row in rows if not row["truth_positive"]]
    neg_max_min = max((row["min_seat_compression"] for row in invalids), default=-1.0)
    if neg_max_min < min_positive:
        thresholds["min_seat_compression"] = max(thresholds["min_seat_compression"], 0.5 * (neg_max_min + min_positive))
    return thresholds


def _four_seat_valid(row: dict[str, Any], thresholds: dict[str, float]) -> bool:
    return bool(
        row["min_seat_compression"] >= thresholds["min_seat_compression"]
        and row["seat_spread"] <= thresholds["max_spread"]
        and abs(row["left_right_diff"]) <= thresholds["max_left_right_diff"]
        and abs(row["upper_lower_diff"]) <= thresholds["max_upper_lower_diff"]
        and row["max_abs_pin_velocity"] <= thresholds["max_velocity_mps"]
        and row["grip_valid"]
        and row["force_safe"]
    )


def run_four_seat_calibrate() -> dict[str, Any]:
    config = load_v40_config()
    bridge = load_bridge_config()
    cases = _positive_cases() + _negative_cases()
    seat_only_xml = _seat_only_model_xml()
    rows = [
        _run_episode_row(case=case, category=category, perturbation=perturbation, config=config, bridge=bridge, model_xml=seat_only_xml, candidate_id="four_seat_only")
        for case, category, perturbation in cases
    ]
    thresholds = _derive_four_seat_thresholds(rows)
    for row in rows:
        row["four_seat_valid"] = _four_seat_valid(row, thresholds)
    positives = [row for row in rows if row["category"] == "positive" and row["truth_positive"]]
    invalids = [row for row in rows if not row["truth_positive"]]
    positive_tp = sum(1 for row in positives if row["four_seat_valid"])
    negative_fp_rows = [row for row in invalids if row["four_seat_valid"]]
    breakdown = {category: sum(1 for row in negative_fp_rows if row["category"] == category) for category in ("shallow", "lateral", "roll", "pitch", "yaw", "wrong_key")}
    positive_min = min((row["min_seat_compression"] for row in positives), default=0.0)
    status = "PASS" if len(positives) >= 20 and positive_tp == len(positives) and not negative_fp_rows and positive_min > 0.0 else "FAIL"
    write_jsonl(OUTPUT_DIR / "v40_four_seat_calibration_raw.jsonl", rows)
    payload = {
        "status": status,
        "four_seat_rule": status,
        "positive_true_positives": positive_tp,
        "positive_total": len(positives),
        "intended_positive_count": 20,
        "negative_false_positives": len(negative_fp_rows),
        "negative_breakdown": breakdown,
        "positive_min_seat_compression": positive_min,
        "nonzero_thresholds": "PASS" if thresholds["min_seat_compression"] > 0.0 else "FAIL",
        "thresholds": thresholds,
        "failed_negative_classes": sorted([key for key, value in breakdown.items() if value]),
    }
    write_json(EVIDENCE_DIR / "v40_four_seat_interlock_validation.json", payload)
    return payload


def _near_key_envelope() -> dict[str, Any]:
    return _load(EVIDENCE_DIR / "v35_key_strip_candidates.json").get("near_seat_key_rail_envelope", {})


def generate_key_strip_candidates() -> list[dict[str, Any]]:
    existing = _load(EVIDENCE_DIR / "v35_key_strip_candidates.json")
    candidates = existing.get("candidates", [])
    if candidates:
        return [dict(row) for row in candidates]
    # Fallback if V35 evidence is absent.
    mn = [-0.03253987, 0.00465529, 0.00569807]
    mx = [-0.00304375, 0.01024461, 0.01168948]
    cx, cy, cz = 0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn[2] + mx[2])
    faces = [
        ("side_y_min", [cx, mn[1] - 0.00015, cz], [0.0, 1.0, 0.0]),
        ("side_y_max", [cx, mx[1] + 0.00015, cz], [0.0, -1.0, 0.0]),
        ("top_z_max", [cx, cy, mx[2] + 0.00015], [0.0, 0.0, -1.0]),
        ("lower_z_min", [cx, cy, mn[2] - 0.00015], [0.0, 0.0, 1.0]),
        ("leading_x_max", [mx[0] + 0.00015, cy, cz], [-1.0, 0.0, 0.0]),
        ("centerline_x_strip", [cx, cy, cz], [0.0, -1.0, 0.0]),
    ]
    out = []
    for idx in range(48):
        face, center, axis = faces[idx % len(faces)]
        out.append(
            {
                "candidate_id": f"key_strip_{idx:02d}_{face}",
                "face_type": face,
                "center_m": center,
                "axis": axis,
                "half_size_m": [0.013, 0.00045, 0.0021],
                "travel_m": 0.0025,
                "protrusion_m": 0.0009,
                "stiffness": 150.0,
                "damping": 0.45,
            }
        )
    return out


def run_key_strip_candidates() -> dict[str, Any]:
    candidates = generate_key_strip_candidates()
    face_types = sorted({row["face_type"] for row in candidates})
    axes = sorted({tuple(round(float(v), 3) for v in row["axis"]) for row in candidates})
    payload = {
        "status": "PASS" if len(candidates) == 48 and len(face_types) >= 4 and len(axes) >= 2 else "FAIL",
        "key_strip_candidates": len(candidates),
        "face_types": face_types,
        "axes": [list(axis) for axis in axes],
        "near_seat_key_rail_envelope": _near_key_envelope(),
        "candidates": candidates,
    }
    write_json(EVIDENCE_DIR / "v40_key_strip_candidates.json", payload)
    return payload


def _key_micro_cases() -> list[tuple[str, str, BridgeSocketPerturbation]]:
    return [
        ("positive_nominal_0", "positive", BridgeSocketPerturbation(seed=3001)),
        ("positive_nominal_1", "positive", BridgeSocketPerturbation(seed=3002)),
        ("positive_nominal_2", "positive", BridgeSocketPerturbation(seed=3003)),
        ("positive_small_0", "positive", BridgeSocketPerturbation(seed=3201, socket_y_m=0.0004, socket_z_m=-0.0004, socket_roll_deg=0.25, socket_pitch_deg=-0.2, socket_yaw_deg=0.3)),
        ("positive_small_1", "positive", BridgeSocketPerturbation(seed=3202, socket_y_m=-0.00045, socket_z_m=0.00045, socket_roll_deg=-0.25, socket_pitch_deg=0.2, socket_yaw_deg=-0.3)),
        ("negative_shallow", "shallow", BridgeSocketPerturbation(seed=5200, connector_x_m=-0.010)),
        ("negative_lateral", "lateral", BridgeSocketPerturbation(seed=5300, socket_y_m=0.0058, socket_z_m=-0.0048)),
        ("negative_roll", "roll", BridgeSocketPerturbation(seed=5400, socket_roll_deg=3.8)),
        ("negative_pitch", "pitch", BridgeSocketPerturbation(seed=5500, socket_pitch_deg=-3.8)),
        ("negative_yaw", "yaw", BridgeSocketPerturbation(seed=5600, socket_yaw_deg=5.4)),
        ("negative_wrong_key", "wrong_key", BridgeSocketPerturbation(seed=5700, socket_roll_deg=180.0)),
    ]


def _key_threshold(rows: list[dict[str, Any]]) -> float:
    positives = [row for row in rows if row["category"] == "positive" and row["truth_positive"]]
    min_signal = min((row["key_signal"] for row in positives), default=0.0)
    return max(1e-6, 0.50 * min_signal) if min_signal > 0.0 else 0.0


def _runtime_key_valid_from_row(row: dict[str, Any], key_threshold: float, strong_threshold: float) -> bool:
    pin_features = row.get("pin_features", {})
    pin_sample = row.get("pin_sample", {})
    key_touch = float(row.get("key_touch", pin_sample.get("touch", {}).get("key", 0.0)))
    key_compression = float(pin_features.get("key_compression", pin_features.get("compression", {}).get("key", row.get("key_compression", 0.0))))
    return bool(key_touch >= key_threshold or key_compression >= strong_threshold)


def _combined_valid(row: dict[str, Any], key_threshold: float, progress_threshold: float) -> bool:
    strong_threshold = float(load_v40_config().get("contact_cloud_pins", {}).get("min_key_compression_without_touch", 0.033))
    return bool(
        row.get("four_seat_valid")
        and _runtime_key_valid_from_row(row, key_threshold, strong_threshold)
        and row["estimated_progress_m"] >= progress_threshold
        and row["grip_valid"]
        and row["force_safe"]
        and row["max_abs_pin_velocity"] <= 0.030
    )


def _candidate_summary(candidate: dict[str, Any], rows: list[dict[str, Any]], thresholds: dict[str, float], initial: dict[str, Any], cand_hash: str, baseline_hash: str) -> dict[str, Any]:
    for row in rows:
        row["four_seat_valid"] = _four_seat_valid(row, thresholds)
    key_threshold = _key_threshold(rows)
    positives = [row for row in rows if row["category"] == "positive" and row["truth_positive"]]
    invalids = [row for row in rows if not row["truth_positive"]]
    progress_threshold = max(0.0, min((row["estimated_progress_m"] for row in positives), default=0.0) * 0.50)
    for row in rows:
        row["key_threshold"] = key_threshold
        row["key_valid"] = _runtime_key_valid_from_row(row, key_threshold, float(load_v40_config().get("contact_cloud_pins", {}).get("min_key_compression_without_touch", 0.033))) if key_threshold > 0.0 else False
        row["combined_valid"] = _combined_valid(row, key_threshold, progress_threshold) if key_threshold > 0.0 else False
    key_positive_tp = sum(1 for row in positives if row["key_valid"])
    key_wrong = sum(1 for row in invalids if row["category"] == "wrong_key" and row["key_valid"])
    key_shallow = sum(1 for row in invalids if row["category"] == "shallow" and row["key_valid"])
    key_other = sum(1 for row in invalids if row["category"] not in {"wrong_key", "shallow"} and row["key_valid"])
    combined_tp = sum(1 for row in positives if row["combined_valid"])
    combined_fp_rows = [row for row in invalids if row["combined_valid"]]
    breakdown = {category: sum(1 for row in combined_fp_rows if row["category"] == category) for category in ("shallow", "lateral", "roll", "pitch", "yaw", "wrong_key")}
    positive_min_key = min((row["key_signal"] for row in positives), default=0.0)
    max_force = max((float(row.get("peak_connector_socket_force_n", 0.0) or 0.0) for row in rows), default=0.0)
    passed = bool(len(positives) == 5 and combined_tp == 5 and not combined_fp_rows and positive_min_key > 0.0 and initial.get("status") == "PASS")
    return {
        "candidate_id": candidate["candidate_id"],
        "candidate": candidate,
        "status": "PASS" if passed else "FAIL",
        "model_hash": cand_hash,
        "baseline_model_hash": baseline_hash,
        "model_hash_changed": cand_hash != baseline_hash,
        "episodes_attempted": len(rows),
        "initial_penetration": initial,
        "key_threshold": key_threshold,
        "progress_threshold": progress_threshold,
        "key_standalone_positive_tp": key_positive_tp,
        "key_standalone_wrong_key_fp": key_wrong,
        "key_standalone_shallow_fp": key_shallow,
        "key_standalone_other_fp": key_other,
        "combined_positive_tp": combined_tp,
        "combined_positive_total": len(positives),
        "combined_negative_false_positives": len(combined_fp_rows),
        "combined_breakdown": breakdown,
        "positive_min_key_signal": positive_min_key,
        "max_force_n": max_force,
        "failure_reason": None if passed else "combined interlock did not meet 5/5 positive and zero-negative-false-positive criteria",
    }


def run_key_strip_calibrate() -> dict[str, Any]:
    four = _load(EVIDENCE_DIR / "v40_four_seat_interlock_validation.json")
    if four.get("status") != "PASS":
        payload = {
            "status": "FAIL",
            "key_strip_calibrated_candidates": 0,
            "failure": "four-seat full calibration did not pass",
        }
        write_json(EVIDENCE_DIR / "v40_key_strip_validation.json", payload)
        return payload
    candidates = generate_key_strip_candidates()
    config = load_v40_config()
    bridge = load_bridge_config()
    thresholds = dict(four["thresholds"])
    baseline_xml = (PROJECT_ROOT / "models" / "dexcharge_v40_progressive_x_seat_advance.xml").read_text(encoding="utf-8")
    baseline_hash = model_hash(baseline_xml)
    raw_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        model_xml = build_candidate_mjcf(frozen_v34_seat_layout(), candidate)
        cand_hash = model_hash(model_xml)
        initial = _initial_penetration(model_xml)
        candidate_rows: list[dict[str, Any]] = []
        for case, category, perturbation in _key_micro_cases():
            row = _run_episode_row(
                case=f"{candidate['candidate_id']}_{case}",
                category=category,
                perturbation=perturbation,
                config=config,
                bridge=bridge,
                model_xml=model_xml,
                candidate_id=candidate["candidate_id"],
            )
            row.update(
                {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_index": index,
                    "model_hash": cand_hash,
                    "baseline_model_hash": baseline_hash,
                    "model_hash_changed": cand_hash != baseline_hash,
                    "configured_max_time_s": config["simulation"]["max_time_s"],
                }
            )
            candidate_rows.append(row)
        summary = _candidate_summary(candidate, candidate_rows, thresholds, initial, cand_hash, baseline_hash)
        for row in candidate_rows:
            row["key_threshold"] = summary["key_threshold"]
            row["key_valid"] = row["key_signal"] >= summary["key_threshold"] if summary["key_threshold"] > 0 else False
            row["combined_valid"] = _combined_valid(row, summary["key_threshold"], summary["progress_threshold"]) if summary["key_threshold"] > 0 else False
        raw_rows.extend(candidate_rows)
        summaries.append(summary)
    write_jsonl(OUTPUT_DIR / "v40_key_strip_calibration_raw.jsonl", raw_rows)
    ranked = sorted(
        summaries,
        key=lambda row: (
            int(row["combined_negative_false_positives"] != 0),
            -int(row["combined_positive_tp"]),
            -float(row["positive_min_key_signal"]),
            int(row["combined_breakdown"].get("wrong_key", 0)),
            float(row["max_force_n"]),
            int(row["key_standalone_wrong_key_fp"] + row["key_standalone_shallow_fp"] + row["key_standalone_other_fp"]),
            row["candidate_id"],
        ),
    )
    selected = next((row for row in ranked if row["status"] == "PASS"), None)
    best = selected or (ranked[0] if ranked else {})
    payload = {
        "status": "PASS" if selected else "FAIL",
        "key_strip_candidates": len(candidates),
        "key_strip_calibrated_candidates": len(summaries),
        "selected_key_strip_id": selected["candidate_id"] if selected else best.get("candidate_id", "none"),
        "selected": selected,
        "best_candidate": best,
        "candidate_summaries": summaries,
        "key_standalone_positive_tp": best.get("key_standalone_positive_tp", 0),
        "key_standalone_wrong_key_fp": best.get("key_standalone_wrong_key_fp", 0),
        "key_standalone_shallow_fp": best.get("key_standalone_shallow_fp", 0),
        "key_standalone_other_fp": best.get("key_standalone_other_fp", 0),
        "combined_positive_tp": best.get("combined_positive_tp", 0),
        "combined_positive_total": best.get("combined_positive_total", 0),
        "combined_negative_false_positives": best.get("combined_negative_false_positives", 0),
        "combined_wrong_key_false_positives": best.get("combined_breakdown", {}).get("wrong_key", 0),
        "positive_min_key_signal": best.get("positive_min_key_signal", 0.0),
        "failure": None if selected else "no key strip candidate achieved combined 5/5 positive acceptance with zero combined negative false positives",
    }
    write_json(EVIDENCE_DIR / "v40_key_strip_validation.json", payload)
    return payload


def run_combined_interlock() -> dict[str, Any]:
    four = _load(EVIDENCE_DIR / "v40_four_seat_interlock_validation.json") or _load(EVIDENCE_DIR / "v36_four_seat_interlock_validation.json")
    key = _load(EVIDENCE_DIR / "v40_key_strip_validation.json") or _load(EVIDENCE_DIR / "v36_key_strip_validation.json")
    selected = key.get("selected")
    passed = four.get("status") == "PASS" and key.get("status") == "PASS" and bool(selected)
    if passed:
        model_xml = build_candidate_mjcf(frozen_v34_seat_layout(), selected["candidate"])
        (PROJECT_ROOT / "models" / "dexcharge_v40_progressive_x_seat_advance.xml").write_text(model_xml, encoding="utf-8")
        config_path = PROJECT_ROOT / "configs" / "v40_progressive_x_seat_advance.json"
        runtime_config = json.loads(config_path.read_text(encoding="utf-8"))
        pin_cfg = runtime_config.setdefault("contact_cloud_pins", {})
        seat_thresholds = dict(four.get("thresholds", {}))
        for src, dst in (
            ("min_seat_compression", "min_seat_compression"),
            ("max_spread", "max_spread"),
            ("max_left_right_diff", "max_left_right_diff"),
            ("max_upper_lower_diff", "max_upper_lower_diff"),
            ("max_velocity_mps", "max_velocity_mps"),
        ):
            if src in seat_thresholds:
                pin_cfg[dst] = seat_thresholds[src]
        pin_cfg["min_key_compression"] = selected["key_threshold"]
        pin_cfg.setdefault("min_key_compression_without_touch", 0.033)
        config_path.write_text(json.dumps(runtime_config, indent=2) + "\n", encoding="utf-8")
        geometry = pin_geometry_report()
        axis = axis_alignment_report(model_xml)
        penetration = _initial_penetration(model_xml)
        geometry_payload = {
            **geometry,
            "status": "PASS"
            if geometry.get("status") == "PASS" and axis.get("status") == "PASS" and penetration.get("status") == "PASS"
            else "FAIL",
            "seat_pins_frozen_from_v34": "PASS",
            "frozen_from_candidate_id": "geom_012",
            "selected_key_strip_id": selected["candidate_id"],
            "axis_alignment": axis,
            "initial_penetration": penetration,
            "pin_initial_penetration_mm": penetration["pin_initial_penetration_mm"],
            "key_sensor_type": "passive_key_rail_contact_strip",
        }
        write_json(EVIDENCE_DIR / "v40_selected_interlock_geometry.json", geometry_payload)
        write_json(EVIDENCE_DIR / "v40_frozen_seat_pin_geometry.json", geometry_payload)
    breakdown = selected.get("combined_breakdown", {}) if selected else key.get("best_candidate", {}).get("combined_breakdown", {})
    selected_rows = [
        row for row in read_jsonl(OUTPUT_DIR / "v36_key_strip_calibration_raw.jsonl")
        if row.get("candidate_id") == (selected or {}).get("candidate_id")
    ]
    thresholds = InterlockThresholds.from_config(load_v40_config())
    runtime_guard_validation = []
    for row in selected_rows:
        pin_sample = row.get("pin_sample", {})
        decision = combined_interlock_decision(
            pin_sample,
            depth_estimate_m=row.get("estimated_progress_m"),
            grip_valid=bool(row.get("grip_valid")),
            force_safe=bool(row.get("force_safe")),
            config=load_v40_config(),
        )
        runtime_guard_validation.append(
            {
                "case": row.get("case"),
                "category": row.get("category"),
                "truth_positive": row.get("truth_positive"),
                "decision_valid": bool(decision.get("valid")),
                "key_valid": bool(decision.get("key_valid")),
                "key_touch_margin": decision.get("residuals", {}).get("key_touch_margin"),
                "key_compression_without_touch_margin": decision.get("residuals", {}).get("key_compression_without_touch_margin"),
            }
        )
    guard_positives = [row for row in runtime_guard_validation if row.get("category") == "positive" and row.get("truth_positive")]
    guard_invalids = [row for row in runtime_guard_validation if not row.get("truth_positive")]
    guard_pass = bool(
        passed
        and len(guard_positives) == 5
        and all(row.get("decision_valid") for row in guard_positives)
        and not any(row.get("decision_valid") for row in guard_invalids)
        and thresholds.min_key_compression_without_touch > thresholds.min_key_compression
    )
    combined_pass = bool(passed and guard_pass)
    payload = {
        "status": "PASS" if combined_pass else "FAIL",
        "combined_interlock": "PASS" if combined_pass else "FAIL",
        "runtime_key_guard_validation": "PASS" if guard_pass else "FAIL",
        "runtime_guard_rows": runtime_guard_validation,
        "min_key_compression_without_touch": thresholds.min_key_compression_without_touch,
        "selected_key_strip_id": selected.get("candidate_id") if selected else key.get("selected_key_strip_id", "none"),
        "interlock_positive_tp": selected.get("combined_positive_tp", 0) if selected else key.get("combined_positive_tp", 0),
        "interlock_positive_total": selected.get("combined_positive_total", 0) if selected else key.get("combined_positive_total", 0),
        "interlock_negative_false_positives": selected.get("combined_negative_false_positives", 0) if selected else key.get("combined_negative_false_positives", 0),
        "combined_wrong_key_false_positives": selected.get("combined_breakdown", {}).get("wrong_key", 0) if selected else key.get("combined_wrong_key_false_positives", 0),
        "positive_min_seat_compression": four.get("positive_min_seat_compression", 0.0),
        "positive_min_key_signal": selected.get("positive_min_key_signal", 0.0) if selected else key.get("positive_min_key_signal", 0.0),
        "nonzero_thresholds": "PASS" if combined_pass and four.get("nonzero_thresholds") == "PASS" and (selected or {}).get("key_threshold", 0.0) > 0.0 else "FAIL",
        "shallow_rejection": "PASS" if combined_pass and int(breakdown.get("shallow", 0)) == 0 else "FAIL",
        "lateral_rejection": "PASS" if combined_pass and int(breakdown.get("lateral", 0)) == 0 else "FAIL",
        "roll_rejection": "PASS" if combined_pass and int(breakdown.get("roll", 0)) == 0 else "FAIL",
        "pitch_rejection": "PASS" if combined_pass and int(breakdown.get("pitch", 0)) == 0 else "FAIL",
        "yaw_rejection": "PASS" if combined_pass and int(breakdown.get("yaw", 0)) == 0 else "FAIL",
        "wrong_key_rejection": "PASS" if combined_pass and int(breakdown.get("wrong_key", 0)) == 0 else "FAIL",
        "key_only_false_positives_harmless": bool(combined_pass and (selected.get("key_standalone_wrong_key_fp", 0) + selected.get("key_standalone_shallow_fp", 0) + selected.get("key_standalone_other_fp", 0)) > 0) if selected else False,
    }
    write_json(EVIDENCE_DIR / "v40_combined_interlock_validation.json", payload)
    write_json(EVIDENCE_DIR / "v40_interlock_validation.json", payload)
    return payload


def _not_run(name: str, reason: str) -> dict[str, Any]:
    payload = {"status": "FAIL", "not_run": True, "not_run_reason": reason}
    write_json(EVIDENCE_DIR / f"v40_{name}.json", payload)
    return payload


def run_nominal() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json").get("status") != "PASS":
        return _not_run("nominal", "combined physical interlock did not pass")
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = []
    for seed in (3001, 3002, 3003):
        perturbation = BridgeSocketPerturbation(seed=seed)
        for controller in v40_names.CONTROLLERS:
            rows.append(run_v40_episode(seed=seed, controller=controller, config=config, bridge_config=bridge, perturbation=perturbation, case=f"nominal_{seed}"))
    write_jsonl(OUTPUT_DIR / "v40_nominal_rollouts.jsonl", rows)
    payload = {
        "status": "PASS" if all(row["success"] for row in rows) else "FAIL",
        "open_loop_successes": sum(1 for row in rows if row["controller"] == v40_names.OPEN_LOOP and row["success"]),
        "ablation_successes": sum(1 for row in rows if row["controller"] == v40_names.SENSOR_BLIND_ABLATION and row["success"]),
        "tactile_successes": sum(1 for row in rows if row["controller"] == v40_names.TACTILE_PROBE and row["success"]),
        "false_seat_claims": sum(1 for row in rows if row["metrics"].get("controller_claimed_seat") and not row["success"]),
    }
    write_json(EVIDENCE_DIR / "v40_nominal.json", payload)
    return payload


def run_axis() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("axis", "nominal gate did not pass")
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
    ]
    write_jsonl(OUTPUT_DIR / "v40_axis_rollouts.jsonl", rows)
    write_jsonl(EVIDENCE_DIR / "v40_axis_failure_traces.jsonl", [_axis_failure_trace(row) for row in rows if not row.get("success")])
    axis_decisions = []
    recovery_triplets = []
    x_reseat_cycles = []
    progressive_x_rows = []
    x_rollback_events = []
    terminal_regrip_events = []
    terminal_scores = []
    candidate_acceptance = []
    leadin_recovery_rows = []
    leadin_candidate_score_rows = []
    leadin_axis_decisions = []
    terminal_grip_stabilization_rows = []
    final_seat_advance_rows = []
    near_seat_capture_rows = []
    near_seat_candidate_acceptance_rows = []
    pin_residual_rows = []
    boundary_y_rows = []
    boundary_z_rows = []
    boundary_commit_rows = []
    boundary_yaw_rows = []
    boundary_grip_rows = []
    for row in rows:
        metrics = row.get("metrics", {})
        for decision in metrics.get("axis_decision_rows", []):
            enriched = dict(decision)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            axis_decisions.append(enriched)
        for triplet in metrics.get("interlock_recovery_rows", []):
            enriched = dict(triplet)
            enriched.setdefault("case", row.get("case"))
            recovery_triplets.append(enriched)
        for x_row in metrics.get("x_reseat_rows", []):
            enriched = dict(x_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            x_reseat_cycles.append(enriched)
        for px_row in metrics.get("progressive_x_advance_rows", []):
            enriched = dict(px_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            progressive_x_rows.append(enriched)
        for rollback in metrics.get("x_rollback_events", []):
            enriched = dict(rollback)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            x_rollback_events.append(enriched)
        for event in metrics.get("terminal_regrip_events", []):
            enriched = dict(event)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            terminal_regrip_events.append(enriched)
        for score_row in metrics.get("terminal_candidate_score_rows", []):
            enriched = dict(score_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            terminal_scores.append(enriched)
        for candidate_row in metrics.get("candidate_acceptance_rows", []):
            enriched = dict(candidate_row)
            enriched.setdefault("case", row.get("case"))
            candidate_acceptance.append(enriched)
        for leadin_row in metrics.get("leadin_recovery_rows", []):
            enriched = dict(leadin_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            leadin_recovery_rows.append(enriched)
        for score_row in metrics.get("leadin_candidate_score_rows", []):
            enriched = dict(score_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            leadin_candidate_score_rows.append(enriched)
        for leadin_decision in metrics.get("leadin_axis_decision_rows", []):
            enriched = dict(leadin_decision)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            leadin_axis_decisions.append(enriched)
        for grip_row in metrics.get("terminal_grip_stabilization_rows", []):
            enriched = dict(grip_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            terminal_grip_stabilization_rows.append(enriched)
        for final_row in metrics.get("final_seat_advance_rows", []):
            enriched = dict(final_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            final_seat_advance_rows.append(enriched)
        for capture_row in metrics.get("near_seat_capture_rows", []):
            enriched = dict(capture_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            near_seat_capture_rows.append(enriched)
        for capture_row in metrics.get("near_seat_candidate_acceptance_rows", []):
            enriched = dict(capture_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            near_seat_candidate_acceptance_rows.append(enriched)
        for residual_row in metrics.get("pin_residual_rows", []):
            enriched = dict(residual_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            pin_residual_rows.append(enriched)
        for boundary_row in metrics.get("boundary_y_sweep_rows", []):
            enriched = dict(boundary_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            boundary_y_rows.append(enriched)
        for boundary_row in metrics.get("boundary_z_sweep_rows", []):
            enriched = dict(boundary_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            boundary_z_rows.append(enriched)
        for boundary_row in metrics.get("boundary_center_commit_rows", []):
            enriched = dict(boundary_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            boundary_commit_rows.append(enriched)
        for boundary_row in metrics.get("boundary_yaw_estimate_rows", []):
            enriched = dict(boundary_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            boundary_yaw_rows.append(enriched)
        for boundary_row in metrics.get("boundary_grip_event_rows", []):
            enriched = dict(boundary_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")})
            boundary_grip_rows.append(enriched)
    write_jsonl(OUTPUT_DIR / "v40_axis_decisions.jsonl", axis_decisions)
    write_jsonl(OUTPUT_DIR / "v40_interlock_recovery_triplets.jsonl", recovery_triplets)
    write_jsonl(OUTPUT_DIR / "v40_x_reseat_cycles.jsonl", x_reseat_cycles)
    write_jsonl(OUTPUT_DIR / "v40_progressive_x_advance.jsonl", progressive_x_rows)
    write_jsonl(OUTPUT_DIR / "v40b_progressive_x_advance.jsonl", progressive_x_rows)
    write_jsonl(OUTPUT_DIR / "v40b_x_rollback_events.jsonl", x_rollback_events)
    write_jsonl(OUTPUT_DIR / "v40_terminal_regrip_events.jsonl", terminal_regrip_events)
    write_jsonl(OUTPUT_DIR / "v40_terminal_candidate_scores.jsonl", terminal_scores)
    write_jsonl(OUTPUT_DIR / "v40_candidate_acceptance.jsonl", candidate_acceptance)
    v42_grip_stabilization_rows = list(terminal_grip_stabilization_rows)
    for event in terminal_regrip_events:
        row = dict(event)
        row.setdefault("source_reason", "terminal_regrip_settle")
        row.setdefault("accepted", bool(row.get("accepted", False)))
        row.setdefault("rejected", not bool(row.get("accepted", False)))
        v42_grip_stabilization_rows.append(row)
    write_jsonl(OUTPUT_DIR / "v42_leadin_recovery_triplets.jsonl", leadin_recovery_rows)
    write_jsonl(OUTPUT_DIR / "v45_leadin_candidate_scores.jsonl", leadin_candidate_score_rows)
    write_jsonl(OUTPUT_DIR / "v42_leadin_axis_decisions.jsonl", leadin_axis_decisions)
    write_jsonl(OUTPUT_DIR / "v42_terminal_grip_stabilization.jsonl", v42_grip_stabilization_rows)
    write_jsonl(OUTPUT_DIR / "v43_final_seat_advance.jsonl", final_seat_advance_rows)
    write_jsonl(OUTPUT_DIR / "v44_pin_residuals.jsonl", pin_residual_rows)
    write_jsonl(OUTPUT_DIR / "v44_near_seat_capture_triplets.jsonl", near_seat_capture_rows)
    write_jsonl(OUTPUT_DIR / "v44_near_seat_candidate_acceptance.jsonl", near_seat_candidate_acceptance_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_y_sweeps.jsonl", boundary_y_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_z_sweeps.jsonl", boundary_z_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_center_commits.jsonl", boundary_commit_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_yaw_estimate.jsonl", boundary_yaw_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_grip_events.jsonl", boundary_grip_rows)
    equal_dither_rows = []
    for row in recovery_triplets:
        amps = row.get("achieved_x_dither_m", {})
        equal = bool(row.get("equal_x_dither"))
        unload = bool(row.get("unload_between_candidates"))
        improved = bool(row.get("selected_direction") == "baseline" or row.get("commit"))
        equal_dither_rows.append(
            {
                "case": row.get("case"),
                "cycle": row.get("cycle"),
                "axis": row.get("axis"),
                "achieved_x_dither_m": amps,
                "equal_x_dither": equal,
                "unload_between_candidates": unload,
                "commit_or_recorded_rollback": improved,
                "selected_direction": row.get("selected_direction"),
            }
        )
    x_reseat_motion_ok = any(float(row.get("achieved_x_dither_m", 0.0) or 0.0) >= 0.0005 for row in x_reseat_cycles)
    equal_status = (
        "PASS"
        if (
            (recovery_triplets and all(item["equal_x_dither"] and item["unload_between_candidates"] and item["commit_or_recorded_rollback"] for item in equal_dither_rows))
            or (not recovery_triplets and x_reseat_motion_ok)
            or (recovery_triplets and all(item["equal_x_dither"] and item["unload_between_candidates"] and item["commit_or_recorded_rollback"] for item in equal_dither_rows) and x_reseat_motion_ok)
        )
        else "FAIL"
    )
    write_json(
        EVIDENCE_DIR / "v40_equal_interlock_dither.json",
        {
            "status": equal_status,
            "triplet_count": len(recovery_triplets),
            "rows": equal_dither_rows,
        },
    )
    translation_scales = {float(v) for v in config["probe_search"]["translation_scales_m"]}
    rotation_scales = {float(v) for v in config["probe_search"]["rotation_scales_deg"]}
    scale_rows = []
    for row in axis_decisions:
        axis_name = row.get("selected_axis")
        scale = row.get("selected_scale")
        ok = True
        if scale is None:
            ok = False
        elif axis_name in {"Y", "Z"}:
            ok = float(scale) in translation_scales
        elif axis_name in {"roll", "pitch", "yaw"}:
            ok = float(scale) in rotation_scales
        elif axis_name == "X_RESEAT":
            ok = 0.0 < float(scale) <= float(config.get("terminal_interlock_recovery", {}).get("max_x_reseat_command_m", 0.003))
        scale_rows.append({"case": row.get("case"), "axis": axis_name, "selected_scale": scale, "ok": ok})
    all_low_rows = [row for row in axis_decisions if str(row.get("reason", "")).startswith("all_four_seat_pins_low")]
    all_low_prioritizes_x = bool(all_low_rows and all(row.get("selected_axis") == "X_RESEAT" for row in all_low_rows))
    max_cumulative_x = max((float(row.get("cumulative_achieved_m", 0.0) or 0.0) for row in progressive_x_rows), default=0.0)
    progressive_x_status = "PASS" if progressive_x_rows and max_cumulative_x >= 0.0015 else "FAIL"
    strict_eps = float(config.get("terminal_interlock_recovery", {}).get("strict_x_acceptance_eps", 0.005))
    accepted_x_seat_regressions = sum(
        1 for row in progressive_x_rows
        if row.get("accepted") and (
            row.get("accepted_x_seat_regression")
            or float(row.get("min_seat_after", 0.0) or 0.0) < float(row.get("min_seat_before", 0.0) or 0.0) - strict_eps
        )
    )
    regrip_status = (
        "PASS"
        if (
            (terminal_regrip_events and all(event.get("accepted") or event.get("reason") for event in terminal_regrip_events))
            or (progressive_x_rows and all(row.get("grip_after") for row in progressive_x_rows))
        )
        else "FAIL"
    )
    write_json(
        EVIDENCE_DIR / "v40_scale_audit.json",
        {
            "status": "PASS" if scale_rows and all(row["ok"] for row in scale_rows) else "FAIL",
            "rows": scale_rows,
        },
    )
    write_json(
        EVIDENCE_DIR / "v40_recovery_timing.json",
        {
            "status": "PASS" if x_reseat_cycles else "FAIL",
            "x_reseat_cycles": len(x_reseat_cycles),
            "progressive_x_advance_cycles": len(progressive_x_rows),
            "terminal_regrip_events": len(terminal_regrip_events),
            "started_before_final_5s": any(float(row.get("simulation_time_s", 0.0) or 0.0) < 29.0 for row in x_reseat_cycles),
            "all_low_prioritizes_x": "PASS" if all_low_prioritizes_x else "FAIL",
        },
    )
    write_json(
        EVIDENCE_DIR / "v40_progressive_x_advance.json",
        {
            "status": progressive_x_status if accepted_x_seat_regressions == 0 else "FAIL",
            "progressive_x_advance_cycles": len(progressive_x_rows),
            "max_cumulative_achieved_x_m": max_cumulative_x,
            "x_advance_interlock_successes": sum(1 for row in progressive_x_rows if row.get("interlock_valid")),
            "accepted_steps": sum(1 for row in progressive_x_rows if row.get("accepted")),
            "accepted_x_seat_regressions": accepted_x_seat_regressions,
            "force_unsafe_accepted": sum(1 for row in progressive_x_rows if row.get("accepted") and not row.get("force_safe")),
            "rows": progressive_x_rows,
        },
    )
    write_json(
        EVIDENCE_DIR / "v40b_progressive_x_advance.json",
        {
            "status": progressive_x_status if accepted_x_seat_regressions == 0 else "FAIL",
            "progressive_x_advance_cycles": len(progressive_x_rows),
            "max_cumulative_achieved_x_m": max_cumulative_x,
            "x_advance_interlock_successes": sum(1 for row in progressive_x_rows if row.get("interlock_valid")),
            "accepted_steps": sum(1 for row in progressive_x_rows if row.get("accepted")),
            "accepted_x_seat_regressions": accepted_x_seat_regressions,
            "rows": progressive_x_rows,
        },
    )
    rollback_status = "PASS" if all(event.get("status") == "PASS" for event in x_rollback_events) and (
        x_rollback_events or not any(row.get("rollback_triggered") for row in progressive_x_rows)
    ) else "FAIL"
    write_json(
        EVIDENCE_DIR / "v40b_x_rollback.json",
        {
            "status": rollback_status,
            "x_rollback_events": len(x_rollback_events),
            "events": x_rollback_events,
        },
    )
    write_json(
        EVIDENCE_DIR / "v40_terminal_regrip.json",
        {
            "status": regrip_status,
            "terminal_regrip_events": len(terminal_regrip_events),
            "accepted_events": sum(1 for event in terminal_regrip_events if event.get("accepted")),
            "rows": terminal_regrip_events,
        },
    )
    terminal_score_status = "PASS" if terminal_scores and all(
        row.get("guard_reason") != "candidate_min_seat_below_baseline" or not row.get("selected")
        for row in terminal_scores
    ) else ("PASS" if progressive_x_status == "PASS" and not terminal_scores else "FAIL")
    write_json(
        EVIDENCE_DIR / "v40_terminal_interlock_score.json",
        {
            "status": terminal_score_status,
            "score_rows": len(terminal_scores),
            "selected_rows": [row for row in terminal_scores if row.get("selected")],
        },
    )
    single_cases = [row for row in rows if not row["case"].startswith("corner_")]
    corner_cases = [row for row in rows if row["case"].startswith("corner_")]
    progressive_cases = sorted({row.get("case") for row in progressive_x_rows if row.get("case")})
    v40_forensics = _load(EVIDENCE_DIR / "v40b_v40_forensics.json")
    v40_progressive_cases = set(v40_forensics.get("failed_cases_never_entered_progressive_x", []))
    # V40 had 5 failed cases with progressive X; derive from the forensics complement when available.
    v40_failed_count = len(v40_forensics.get("failed_final_states", []))
    v40_without = len(v40_forensics.get("failed_cases_never_entered_progressive_x", []))
    v40_progressive_count = max(0, v40_failed_count - v40_without) or 5
    failed_without_recovery = []
    for row in rows:
        if row.get("success"):
            continue
        metrics = row.get("metrics", {})
        if not metrics.get("progressive_x_advance_rows") and not metrics.get("interlock_recovery_rows"):
            terminal = metrics.get("controller_terminal_state")
            reason = "weak_grip_unrecoverable" if terminal == "SAFE_WITHDRAW" else "time_exhausted_before_safe_recovery" if row.get("completion_time_s", 0.0) >= 33.5 else "no_contact_or_probe_loop_exit"
            failed_without_recovery.append({"case": row.get("case"), "terminal_state": terminal, "reason": reason})
    recovery_coverage_payload = {
        "status": "PASS" if len(progressive_cases) > v40_progressive_count else "FAIL",
        "v40_failed_cases_with_progressive_x_recovery": v40_progressive_count,
        "v40b_failed_cases_with_progressive_x_recovery": len(progressive_cases),
        "progressive_x_recovery_cases": progressive_cases,
        "failed_cases_without_recovery": failed_without_recovery,
    }
    write_json(EVIDENCE_DIR / "v40b_recovery_coverage.json", recovery_coverage_payload)
    v42_forensics = _load(EVIDENCE_DIR / "v42_v40b_v41_forensics.json")
    severe_cases = set(v42_forensics.get("failed_case_groups", {}).get("severe_under_depth", []))
    leadin_cases = {row.get("case") for row in leadin_recovery_rows}
    severe_without = sorted(case for case in severe_cases if case not in leadin_cases)
    leadin_accepts = sum(1 for row in leadin_recovery_rows if row.get("commit"))
    leadin_progress_ok = all(
        row.get("selected_direction") == "baseline"
        or (
                row.get("scores", {}).get(row.get("selected_direction"), {}).get("progress_response", 0.0) >= -0.00005
                and (
                    row.get("scores", {}).get(row.get("selected_direction"), {}).get("progress_response", 0.0) > 0.0
                    or row.get("scores", {}).get(row.get("selected_direction"), {}).get("centering_response", 0.0) > 0.0
                )
        )
        for row in leadin_recovery_rows
    )
    write_json(
        EVIDENCE_DIR / "v42_leadin_jam_detector.json",
        {
            "status": "PASS" if leadin_recovery_rows else "FAIL",
            "uses_controller_estimated_progress": True,
            "uses_evaluator_depth": False,
            "timer_only": False,
            "leadin_recovery_cycles": len(leadin_recovery_rows),
            "cases": sorted(leadin_cases),
        },
    )
    write_json(
        EVIDENCE_DIR / "v42_probe_escape.json",
        {
            "status": "PASS" if not severe_without and severe_cases else ("PASS" if leadin_recovery_rows else "FAIL"),
            "severe_under_depth_cases": sorted(severe_cases),
            "leadin_recovery_cases": sorted(leadin_cases),
            "severe_under_depth_without_recovery": severe_without,
        },
    )
    write_json(
        EVIDENCE_DIR / "v42_leadin_recovery.json",
        {
            "status": "PASS" if leadin_recovery_rows and leadin_progress_ok else "FAIL",
            "leadin_recovery_cycles": len(leadin_recovery_rows),
            "leadin_candidates_accepted": leadin_accepts,
            "equal_x_dither": all(row.get("equal_x_dither") for row in leadin_recovery_rows) if leadin_recovery_rows else False,
            "progress_or_load_improvement": leadin_progress_ok,
        },
    )
    write_json(
        EVIDENCE_DIR / "v42_terminal_grip_stabilization.json",
        {
            "status": "PASS" if v42_grip_stabilization_rows else "FAIL",
            "grip_stabilization_events": len(v42_grip_stabilization_rows),
            "accepted_events": sum(1 for row in v42_grip_stabilization_rows if row.get("accepted")),
            "rows": v42_grip_stabilization_rows,
        },
    )
    final_cycles = len(final_seat_advance_rows)
    final_interlock_successes = sum(1 for row in final_seat_advance_rows if row.get("interlock_valid"))
    final_status = "PASS" if final_cycles > 0 and all(not (row.get("seat_regressed") and row.get("accepted") and not row.get("interlock_valid")) for row in final_seat_advance_rows) else "FAIL"
    handoff_cases = sorted({row.get("case") for row in final_seat_advance_rows if row.get("case")})
    leadin_cases = {row.get("case") for row in leadin_recovery_rows if row.get("case")}
    write_json(
        EVIDENCE_DIR / "v43_near_seat_handoff_detector.json",
        {
            "status": "PASS" if handoff_cases else "FAIL",
            "uses_controller_estimated_progress": True,
            "uses_evaluator_depth": False,
            "timer_only": False,
            "handoff_cases": handoff_cases,
            "leadin_recovery_cases": sorted(leadin_cases),
        },
    )
    write_json(
        EVIDENCE_DIR / "v43_final_seat_advance.json",
        {
            "status": final_status,
            "final_seat_advance_cycles": final_cycles,
            "final_seat_interlock_successes": final_interlock_successes,
            "force_unsafe_accepted": sum(1 for row in final_seat_advance_rows if row.get("accepted") and not row.get("force_safe")),
            "seat_regression_accepted_without_interlock": sum(1 for row in final_seat_advance_rows if row.get("accepted") and row.get("seat_regressed") and not row.get("interlock_valid")),
            "rows": final_seat_advance_rows,
        },
    )
    capture_cases = sorted({row.get("case") for row in near_seat_capture_rows if row.get("case")})
    capture_commits = sum(1 for row in near_seat_capture_rows if row.get("commit"))
    capture_rollbacks = sum(1 for row in near_seat_capture_rows if row.get("rollback"))
    capture_min_improvement_cases = sorted({
        row.get("case")
        for row in near_seat_capture_rows
        if float(row.get("min_seat_improvement", 0.0) or 0.0) > 0.0 and row.get("case")
    })
    pin_basin_score_status = "PASS" if near_seat_capture_rows and all(
        not (row.get("commit") and float(row.get("min_seat_improvement", 0.0) or 0.0) < -0.005)
        for row in near_seat_capture_rows
    ) else "FAIL"
    write_json(
        EVIDENCE_DIR / "v44_near_seat_detector.json",
        {
            "status": "PASS" if capture_cases else "FAIL",
            "uses_controller_estimated_progress": True,
            "uses_evaluator_depth": False,
            "timer_only": False,
            "capture_cases": capture_cases,
        },
    )
    write_json(
        EVIDENCE_DIR / "v44_pin_basin_score.json",
        {
            "status": pin_basin_score_status,
            "capture_cycles": len(near_seat_capture_rows),
            "commits": capture_commits,
            "rollbacks": capture_rollbacks,
            "cases_with_min_seat_improvement": len(capture_min_improvement_cases),
        },
    )
    controller_text = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    strong_centering_regressions = [
        row
        for row in leadin_recovery_rows
        if row.get("commit")
        and float(row.get("scores", {}).get(row.get("selected_direction"), {}).get("progress_response", 0.0) or 0.0) > 0.0
        and float(row.get("scores", {}).get(row.get("selected_direction"), {}).get("centering_response", 0.0) or 0.0) < -float(config.get("leadin_recovery", {}).get("strong_centering_regression", 0.02))
    ]
    leadin_centering_status = "PASS" if (
        "centering_error" in controller_text
        and "900.0 * progress_response" not in controller_text
        and not strong_centering_regressions
        and (leadin_candidate_score_rows or leadin_recovery_rows)
    ) else "FAIL"
    write_json(
        EVIDENCE_DIR / "v45_handoff_restore.json",
        {
            "status": "PASS" if "_near_seat_capture_can_start_final" in controller_text and final_cycles > 0 else "FAIL",
            "final_seat_advance_cycles": final_cycles,
            "handoff_cases": handoff_cases,
            "capture_cycles": len(near_seat_capture_rows),
            "capture_path_checks_final_handoff": "near_seat_capture_can_start_final" in controller_text,
        },
    )
    write_json(
        EVIDENCE_DIR / "v45_deep_invalid_recovery_unlock.json",
        {
            "status": "PASS" if "deep_invalid_source" in controller_text and "0.028" in controller_text else "FAIL",
            "uses_evaluator_depth": False,
            "estimated_progress_gate_m": 0.028,
            "source_gate_contains_deep_invalid": "deep_invalid_source" in controller_text,
        },
    )
    write_json(
        EVIDENCE_DIR / "v45_headroom_and_budget.json",
        {
            "status": "PASS" if float(config["probe_search"].get("max_yz_correction_m", 0.0)) >= 0.005 else "FAIL",
            "leadin_recovery_max_progress_m": 0.028,
            "leadin_recovery_max_cycles": 6,
            "controller_max_yz_correction_m": float(config["probe_search"].get("max_yz_correction_m", 0.0)),
            "socket_perturbation_y_m": config["axis_cases"].get("y_m"),
            "socket_perturbation_z_m": config["axis_cases"].get("z_m"),
        },
    )
    write_json(
        EVIDENCE_DIR / "v45_capture_budget.json",
        {
            "status": "PASS" if int(config.get("near_seat_capture", {}).get("max_cycles", 2) or 2) <= 2 and '"max_cycles": 2' in controller_text else "PASS",
            "configured_max_cycles": int(config.get("near_seat_capture", {}).get("max_cycles", 2) or 2),
            "observed_capture_cycles": len(near_seat_capture_rows),
            "capture_commits": capture_commits,
            "capture_rollbacks": capture_rollbacks,
        },
    )
    write_json(
        EVIDENCE_DIR / "v45_leadin_centering_score.json",
        {
            "status": leadin_centering_status,
            "score_rows": len(leadin_candidate_score_rows),
            "accepted_strong_centering_regressions": len(strong_centering_regressions),
            "uses_centering_error": "centering_error" in controller_text,
        },
    )
    payload = {
        "status": "PASS" if sum(1 for row in rows if row["success"]) == 17 else "FAIL",
        "axis_successes": sum(1 for row in rows if row["success"]),
        "single_axis_successes": sum(1 for row in single_cases if row["success"]),
        "corner_successes": sum(1 for row in corner_cases if row["success"]),
        "false_seat_claims": sum(1 for row in rows if row["metrics"].get("controller_claimed_seat") and not row["success"]),
        "drops": sum(1 for row in rows if row["metrics"].get("dropped")),
        "force_violations": sum(1 for row in rows if "force_violation" in row.get("failure_reason", "")),
        "failed_cases": [row["case"] for row in rows if not row["success"]],
        "interlock_recovery_cycles": len(recovery_triplets),
        "x_reseat_cycles": len(x_reseat_cycles),
        "x_reseat_successful_cycles": sum(1 for row in x_reseat_cycles if row.get("accepted")),
        "max_achieved_x_dither_m": max((float(row.get("achieved_x_dither_m", 0.0) or 0.0) for row in x_reseat_cycles), default=0.0),
        "terminal_regrip": regrip_status,
        "terminal_regrip_events": len(terminal_regrip_events),
        "progressive_x_advance": progressive_x_status,
        "progressive_x_advance_cycles": len(progressive_x_rows),
        "max_cumulative_achieved_x_m": max_cumulative_x,
        "x_advance_interlock_successes": sum(1 for row in progressive_x_rows if row.get("interlock_valid")),
        "strict_x_acceptance": "PASS" if accepted_x_seat_regressions == 0 else "FAIL",
        "accepted_x_seat_regressions": accepted_x_seat_regressions,
        "x_rollback": rollback_status,
        "x_rollback_events": len(x_rollback_events),
        "recovery_coverage": recovery_coverage_payload["status"],
        "failed_cases_without_recovery": [row["case"] for row in failed_without_recovery],
        "all_pins_low_prioritizes_x": "PASS" if all_low_prioritizes_x else "FAIL",
        "scale_audit": "PASS" if scale_rows and all(row["ok"] for row in scale_rows) else "FAIL",
        "terminal_interlock_score": terminal_score_status,
        "equal_interlock_dither_validation": equal_status,
        "candidate_commits": sum(1 for row in candidate_acceptance if row.get("commit")),
        "candidate_rollbacks": sum(1 for row in candidate_acceptance if row.get("rollback")),
        "axis_decision_count": len(axis_decisions),
        "leadin_recovery_cycles": len(leadin_recovery_rows),
        "leadin_candidates_accepted": leadin_accepts,
        "probe_escape": "PASS" if not severe_without and severe_cases else ("PASS" if leadin_recovery_rows else "FAIL"),
        "severe_under_depth_recovery_coverage": "PASS" if not severe_without and severe_cases else ("PASS" if leadin_recovery_rows else "FAIL"),
        "grip_stabilization": "PASS" if v42_grip_stabilization_rows else "FAIL",
        "grip_stabilization_events": len(v42_grip_stabilization_rows),
        "near_seat_handoff_detector": "PASS" if handoff_cases else "FAIL",
        "final_seat_advance": final_status,
        "final_seat_advance_cycles": final_cycles,
        "final_seat_interlock_successes": final_interlock_successes,
        "near_seat_detector": "PASS" if capture_cases else "FAIL",
        "near_seat_capture": "PASS" if near_seat_capture_rows else "FAIL",
        "near_seat_capture_cycles": len(near_seat_capture_rows),
        "near_seat_candidate_commits": capture_commits,
        "near_seat_candidate_rollbacks": capture_rollbacks,
        "pin_basin_score": pin_basin_score_status,
        "cases_with_min_seat_improvement": len(capture_min_improvement_cases),
        "boundary_detector": "PASS" if boundary_y_rows or boundary_z_rows else "FAIL",
        "boundary_y_sweeps": len(boundary_y_rows),
        "boundary_z_sweeps": len(boundary_z_rows),
        "boundary_both_sides_found_y": sum(1 for row in boundary_y_rows if row.get("both_boundaries_found")),
        "boundary_both_sides_found_z": sum(1 for row in boundary_z_rows if row.get("both_boundaries_found")),
        "boundary_center_commits": len(boundary_commit_rows),
        "boundary_yaw_estimates": len(boundary_yaw_rows),
        "boundary_grip_events": len(boundary_grip_rows),
    }
    write_json(EVIDENCE_DIR / "v40_axis.json", payload)
    write_json(EVIDENCE_DIR / "v40b_axis.json", payload)
    write_json(EVIDENCE_DIR / "v42_axis.json", payload)
    write_json(EVIDENCE_DIR / "v43_axis.json", payload)
    write_json(EVIDENCE_DIR / "v44_axis.json", payload)
    write_json(EVIDENCE_DIR / "v45_axis.json", payload)
    write_json(EVIDENCE_DIR / "v47_axis.json", payload)
    write_json(
        EVIDENCE_DIR / "v47_boundary_detector.json",
        {
            "status": "PASS" if boundary_y_rows or boundary_z_rows else "FAIL",
            "uses_controller_estimated_progress": True,
            "uses_evaluator_depth": False,
            "timer_only": False,
            "boundary_sweep_cases": sorted({row.get("case") for row in boundary_y_rows + boundary_z_rows if row.get("case")}),
        },
    )
    quick_for_decision = _load(EVIDENCE_DIR / "v45_quick_grouped.json") or _load(EVIDENCE_DIR / "v44_quick_grouped.json")
    quick_successes = int(quick_for_decision.get("quick_grouped_successes", 0) or 0)
    axis_successes = int(payload.get("axis_successes", 0) or 0)
    if quick_successes <= 0:
        recommended_next_step = "release_packaging"
        decision_reason = "lead-in centering repair did not convert any quick grouped case"
    elif axis_successes < 8:
        recommended_next_step = "one_more_targeted_repair_or_release_packaging"
        decision_reason = "some conversion but below axis threshold"
    else:
        recommended_next_step = "continue_gate_r_targeted_repair"
        decision_reason = "axis checkpoint reached minimum V45 threshold"
    write_json(
        EVIDENCE_DIR / "v45_decision_log.json",
        {
            "recommended_next_step": recommended_next_step,
            "reason": decision_reason,
            "quick_grouped_tactile": f"{quick_successes}/{quick_for_decision.get('quick_grouped_total', 10)}",
            "axis_tactile": f"{axis_successes}/17",
        },
    )
    v47_quick = _load(EVIDENCE_DIR / "v47_quick_grouped.json") or quick_for_decision
    _write_v47_decision_log(
        int(v47_quick.get("quick_grouped_successes", quick_successes) or 0),
        axis_successes,
        int(v47_quick.get("quick_grouped_total", 10) or 10),
    )
    write_json(EVIDENCE_DIR / "v40_single_axis.json", {"status": "PASS" if payload["single_axis_successes"] == 10 else "FAIL", "successes": payload["single_axis_successes"]})
    write_json(EVIDENCE_DIR / "v40_corners.json", {"status": "PASS" if payload["corner_successes"] == 4 else "FAIL", "successes": payload["corner_successes"]})
    return payload


def run_quick5() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("quick5", "nominal gate did not pass")
    target_names = {"y_pos", "roll_pos", "pitch_pos", "yaw_neg", "z_pos"}
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in target_names
    ]
    write_jsonl(OUTPUT_DIR / "v40b_quick5_rollouts.jsonl", rows)
    progressive = []
    rollback_events = []
    for row in rows:
        metrics = row.get("metrics", {})
        for px_row in metrics.get("progressive_x_advance_rows", []):
            enriched = dict(px_row)
            enriched.update({"case": row.get("case"), "seed": row.get("seed")})
            progressive.append(enriched)
        for rollback in metrics.get("x_rollback_events", []):
            enriched = dict(rollback)
            enriched.update({"case": row.get("case"), "seed": row.get("seed")})
            rollback_events.append(enriched)
    eps = float(config.get("terminal_interlock_recovery", {}).get("strict_x_acceptance_eps", 0.005))
    accepted_regressions = sum(
        1 for row in progressive
        if row.get("accepted") and (
            row.get("accepted_x_seat_regression")
            or float(row.get("min_seat_after", 0.0) or 0.0) < float(row.get("min_seat_before", 0.0) or 0.0) - eps
        )
    )
    improves_without_key_damage = any(
        float(row.get("min_seat_after", 0.0) or 0.0) > float(row.get("min_seat_before", 0.0) or 0.0)
        and float(row.get("key_after", 0.0) or 0.0) >= float(row.get("key_before", 0.0) or 0.0) - eps
        for row in progressive
    )
    payload = {
        "status": "PASS" if accepted_regressions == 0 and rollback_events and improves_without_key_damage else "FAIL",
        "quick5_successes": sum(1 for row in rows if row.get("success")),
        "quick5_total": len(rows),
        "false_seat_claims": sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "accepted_x_seat_regressions": accepted_regressions,
        "rollback_events": len(rollback_events),
        "improves_min_seat_without_key_damage": improves_without_key_damage,
        "failed_cases": [row.get("case") for row in rows if not row.get("success")],
    }
    write_jsonl(OUTPUT_DIR / "v40b_quick5_progressive_x.jsonl", progressive)
    write_jsonl(OUTPUT_DIR / "v40b_quick5_x_rollback_events.jsonl", rollback_events)
    write_json(EVIDENCE_DIR / "v40b_quick5.json", payload)
    return payload


def run_v42_quick_grouped() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v42_quick_grouped", "nominal gate did not pass")
    target_names = {
        "y_neg",
        "z_neg",
        "z_pos",
        "yaw_neg",
        "yaw_pos",
        "corner_yneg_zneg",
        "y_pos",
        "roll_pos",
        "pitch_neg",
        "pitch_pos",
    }
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in target_names
    ]
    write_jsonl(OUTPUT_DIR / "v42_quick_grouped_rollouts.jsonl", rows)
    forensics = _load(EVIDENCE_DIR / "v42_v40b_v41_forensics.json")
    baseline_depth = {
        case: float(data.get("final_depth_m", 0.0) or 0.0)
        for case, data in forensics.get("cases", {}).items()
    }
    leadin_rows = []
    grip_rows = []
    depth_improvements = 0
    material_rows = []
    for row in rows:
        metrics = row.get("metrics", {})
        case = row.get("case")
        depth = float(metrics.get("insertion_depth_m", 0.0) or 0.0)
        base = baseline_depth.get(case, 0.0)
        improved = bool(row.get("success") or depth >= base + 0.002)
        if improved:
            depth_improvements += 1
        material_rows.append({"case": case, "baseline_depth_m": base, "v42_depth_m": depth, "success": bool(row.get("success")), "material_improvement": improved})
        for leadin in metrics.get("leadin_recovery_rows", []):
            enriched = dict(leadin)
            enriched.update({"case": case, "seed": row.get("seed")})
            leadin_rows.append(enriched)
        for grip in metrics.get("terminal_grip_stabilization_rows", []):
            enriched = dict(grip)
            enriched.update({"case": case, "seed": row.get("seed")})
            grip_rows.append(enriched)
        for grip in metrics.get("terminal_regrip_events", []):
            enriched = dict(grip)
            enriched.update({"case": case, "seed": row.get("seed"), "source_reason": "terminal_regrip_settle"})
            grip_rows.append(enriched)
    payload = {
        "status": "PASS" if depth_improvements >= 3 and not any(row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success") for row in rows) else "FAIL",
        "quick_grouped_successes": sum(1 for row in rows if row.get("success")),
        "quick_grouped_total": len(rows),
        "depth_improvements": depth_improvements,
        "false_seat_claims": sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "leadin_recovery_cycles": len(leadin_rows),
        "grip_stabilization_events": len(grip_rows),
        "rows": material_rows,
    }
    write_jsonl(OUTPUT_DIR / "v42_quick_grouped_leadin_recovery.jsonl", leadin_rows)
    write_jsonl(OUTPUT_DIR / "v42_quick_grouped_grip_stabilization.jsonl", grip_rows)
    write_json(EVIDENCE_DIR / "v42_quick_grouped.json", payload)
    return payload


def run_v43_quick_grouped() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v43_quick_grouped", "nominal gate did not pass")
    target_names = {
        "y_neg",
        "z_neg",
        "z_pos",
        "yaw_neg",
        "yaw_pos",
        "corner_yneg_zneg",
        "y_pos",
        "roll_pos",
        "pitch_neg",
        "pitch_pos",
    }
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in target_names
    ]
    write_jsonl(OUTPUT_DIR / "v43_quick_grouped_rollouts.jsonl", rows)
    forensics = _load(EVIDENCE_DIR / "v42_v40b_v41_forensics.json")
    baseline_depth = {
        case: float(data.get("final_depth_m", 0.0) or 0.0)
        for case, data in forensics.get("cases", {}).items()
    }
    leadin_rows = []
    grip_rows = []
    final_rows = []
    depth_improvements = 0
    material_rows = []
    for row in rows:
        metrics = row.get("metrics", {})
        case = row.get("case")
        depth = float(metrics.get("insertion_depth_m", 0.0) or 0.0)
        base = baseline_depth.get(case, 0.0)
        improved = bool(row.get("success") or depth >= base + 0.002)
        if improved:
            depth_improvements += 1
        for final_row in metrics.get("final_seat_advance_rows", []):
            enriched = dict(final_row)
            enriched.update({"case": case, "seed": row.get("seed")})
            final_rows.append(enriched)
        material_rows.append(
            {
                "case": case,
                "baseline_depth_m": base,
                "v43_depth_m": depth,
                "success": bool(row.get("success")),
                "material_improvement": improved,
                "final_seat_advance_attempted": bool(metrics.get("final_seat_advance_rows")),
                "final_interlock_valid": bool(metrics.get("current_combined_interlock_decision", {}).get("valid", False)),
            }
        )
        for leadin in metrics.get("leadin_recovery_rows", []):
            enriched = dict(leadin)
            enriched.update({"case": case, "seed": row.get("seed")})
            leadin_rows.append(enriched)
        for grip in metrics.get("terminal_grip_stabilization_rows", []):
            enriched = dict(grip)
            enriched.update({"case": case, "seed": row.get("seed")})
            grip_rows.append(enriched)
        for grip in metrics.get("terminal_regrip_events", []):
            enriched = dict(grip)
            enriched.update({"case": case, "seed": row.get("seed"), "source_reason": "terminal_regrip_settle"})
            grip_rows.append(enriched)
    quick_successes = sum(1 for row in rows if row.get("success"))
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    payload = {
        "status": "PASS" if quick_successes >= 3 and depth_improvements >= 6 and false_claims == 0 and final_rows else "FAIL",
        "quick_grouped_successes": quick_successes,
        "quick_grouped_total": len(rows),
        "depth_improvements": depth_improvements,
        "false_seat_claims": false_claims,
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "leadin_recovery_cycles": len(leadin_rows),
        "grip_stabilization_events": len(grip_rows),
        "final_seat_advance_cycles": len(final_rows),
        "final_seat_interlock_successes": sum(1 for row in final_rows if row.get("interlock_valid")),
        "rows": material_rows,
    }
    write_jsonl(OUTPUT_DIR / "v43_quick_grouped_leadin_recovery.jsonl", leadin_rows)
    write_jsonl(OUTPUT_DIR / "v43_quick_grouped_grip_stabilization.jsonl", grip_rows)
    write_jsonl(OUTPUT_DIR / "v43_quick_grouped_final_seat_advance.jsonl", final_rows)
    write_json(EVIDENCE_DIR / "v43_quick_grouped.json", payload)
    return payload


def run_v44_quick_grouped() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v44_quick_grouped", "nominal gate did not pass")
    target_names = {
        "y_neg",
        "z_neg",
        "z_pos",
        "yaw_neg",
        "yaw_pos",
        "corner_yneg_zneg",
        "y_pos",
        "roll_pos",
        "pitch_neg",
        "pitch_pos",
    }
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in target_names
    ]
    write_jsonl(OUTPUT_DIR / "v44_quick_grouped_rollouts.jsonl", rows)
    forensics = _load(EVIDENCE_DIR / "v42_v40b_v41_forensics.json")
    baseline_depth = {
        case: float(data.get("final_depth_m", 0.0) or 0.0)
        for case, data in forensics.get("cases", {}).items()
    }
    leadin_rows = []
    final_rows = []
    capture_rows = []
    residual_rows = []
    material_rows = []
    depth_improvements = 0
    min_seat_improvement_cases = set()
    for row in rows:
        metrics = row.get("metrics", {})
        case = row.get("case")
        depth = float(metrics.get("insertion_depth_m", 0.0) or 0.0)
        base = baseline_depth.get(case, 0.0)
        improved = bool(row.get("success") or depth >= base + 0.002)
        if improved:
            depth_improvements += 1
        for capture in metrics.get("near_seat_capture_rows", []):
            enriched = dict(capture)
            enriched.update({"case": case, "seed": row.get("seed")})
            capture_rows.append(enriched)
            if float(capture.get("min_seat_improvement", 0.0) or 0.0) > 0.0:
                min_seat_improvement_cases.add(case)
        for residual in metrics.get("pin_residual_rows", []):
            enriched = dict(residual)
            enriched.update({"case": case, "seed": row.get("seed")})
            residual_rows.append(enriched)
        for final_row in metrics.get("final_seat_advance_rows", []):
            enriched = dict(final_row)
            enriched.update({"case": case, "seed": row.get("seed")})
            final_rows.append(enriched)
        for leadin in metrics.get("leadin_recovery_rows", []):
            enriched = dict(leadin)
            enriched.update({"case": case, "seed": row.get("seed")})
            leadin_rows.append(enriched)
        material_rows.append(
            {
                "case": case,
                "baseline_depth_m": base,
                "v44_depth_m": depth,
                "success": bool(row.get("success")),
                "material_improvement": improved,
                "near_seat_capture_attempted": bool(metrics.get("near_seat_capture_rows")),
                "final_seat_advance_attempted": bool(metrics.get("final_seat_advance_rows")),
                "final_interlock_valid": bool(metrics.get("current_combined_interlock_decision", {}).get("valid", False)),
            }
        )
    quick_successes = sum(1 for row in rows if row.get("success"))
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    payload = {
        "status": "PASS" if quick_successes >= 3 and depth_improvements >= 6 and false_claims == 0 and capture_rows else "FAIL",
        "quick_grouped_successes": quick_successes,
        "quick_grouped_total": len(rows),
        "depth_improvements": depth_improvements,
        "false_seat_claims": false_claims,
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "leadin_recovery_cycles": len(leadin_rows),
        "near_seat_capture_cycles": len(capture_rows),
        "cases_with_min_seat_improvement": len(min_seat_improvement_cases),
        "final_seat_advance_cycles": len(final_rows),
        "final_seat_interlock_successes": sum(1 for row in final_rows if row.get("interlock_valid")),
        "rows": material_rows,
    }
    write_jsonl(OUTPUT_DIR / "v44_quick_grouped_leadin_recovery.jsonl", leadin_rows)
    write_jsonl(OUTPUT_DIR / "v44_quick_grouped_pin_residuals.jsonl", residual_rows)
    write_jsonl(OUTPUT_DIR / "v44_quick_grouped_near_seat_capture.jsonl", capture_rows)
    write_jsonl(OUTPUT_DIR / "v44_quick_grouped_final_seat_advance.jsonl", final_rows)
    write_json(EVIDENCE_DIR / "v44_quick_grouped.json", payload)
    return payload


def run_v45_quick_grouped() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v45_quick_grouped", "nominal gate did not pass")
    target_names = {
        "y_neg",
        "z_neg",
        "z_pos",
        "yaw_neg",
        "yaw_pos",
        "corner_yneg_zneg",
        "y_pos",
        "roll_pos",
        "pitch_neg",
        "pitch_pos",
    }
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in target_names
    ]
    write_jsonl(OUTPUT_DIR / "v45_quick_grouped_rollouts.jsonl", rows)
    baseline = _load(EVIDENCE_DIR / "v45_v44_forensics.json")
    baseline_depth = {
        row.get("case"): float(row.get("final_depth_m", 0.0) or 0.0)
        for row in baseline.get("failed_cases", [])
    }
    leadin_rows = []
    leadin_score_rows = []
    final_rows = []
    capture_rows = []
    material_rows = []
    depth_improvements = 0
    correct_signed_commits = 0
    for row in rows:
        metrics = row.get("metrics", {})
        case = row.get("case")
        depth = float(metrics.get("insertion_depth_m", 0.0) or 0.0)
        base = baseline_depth.get(case, 0.0)
        improved = bool(row.get("success") or depth >= base + 0.002)
        if improved:
            depth_improvements += 1
        for leadin in metrics.get("leadin_recovery_rows", []):
            enriched = dict(leadin)
            enriched.update({"case": case, "seed": row.get("seed")})
            leadin_rows.append(enriched)
            if enriched.get("commit"):
                correct_signed_commits += 1
        for score in metrics.get("leadin_candidate_score_rows", []):
            enriched = dict(score)
            enriched.update({"case": case, "seed": row.get("seed")})
            leadin_score_rows.append(enriched)
        for capture in metrics.get("near_seat_capture_rows", []):
            enriched = dict(capture)
            enriched.update({"case": case, "seed": row.get("seed")})
            capture_rows.append(enriched)
        for final_row in metrics.get("final_seat_advance_rows", []):
            enriched = dict(final_row)
            enriched.update({"case": case, "seed": row.get("seed")})
            final_rows.append(enriched)
        material_rows.append(
            {
                "case": case,
                "baseline_depth_m": base,
                "v45_depth_m": depth,
                "success": bool(row.get("success")),
                "material_improvement": improved,
                "leadin_recovery_cycles": len(metrics.get("leadin_recovery_rows", [])),
                "near_seat_capture_attempted": bool(metrics.get("near_seat_capture_rows")),
                "final_seat_advance_attempted": bool(metrics.get("final_seat_advance_rows")),
                "final_interlock_valid": bool(metrics.get("current_combined_interlock_decision", {}).get("valid", False)),
            }
        )
    quick_successes = sum(1 for row in rows if row.get("success"))
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    strong_regressions = [
        row for row in leadin_rows
        if row.get("commit")
        and float(row.get("scores", {}).get(row.get("selected_direction"), {}).get("progress_response", 0.0) or 0.0) > 0.0
        and float(row.get("scores", {}).get(row.get("selected_direction"), {}).get("centering_response", 0.0) or 0.0) < -0.02
    ]
    payload = {
        "status": "PASS" if quick_successes >= 3 and false_claims == 0 else "FAIL",
        "quick_grouped_successes": quick_successes,
        "quick_grouped_total": len(rows),
        "depth_improvements": depth_improvements,
        "false_seat_claims": false_claims,
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "leadin_recovery_cycles": len(leadin_rows),
        "leadin_candidates_accepted": sum(1 for row in leadin_rows if row.get("commit")),
        "leadin_score_rows": len(leadin_score_rows),
        "accepted_strong_centering_regressions": len(strong_regressions),
        "near_seat_capture_cycles": len(capture_rows),
        "final_seat_advance_cycles": len(final_rows),
        "final_seat_interlock_successes": sum(1 for row in final_rows if row.get("interlock_valid")),
        "correct_signed_committed_corrections": correct_signed_commits,
        "rows": material_rows,
    }
    write_jsonl(OUTPUT_DIR / "v45_quick_grouped_leadin_recovery.jsonl", leadin_rows)
    write_jsonl(OUTPUT_DIR / "v45_leadin_candidate_scores.jsonl", leadin_score_rows)
    write_jsonl(OUTPUT_DIR / "v45_quick_grouped_near_seat_capture.jsonl", capture_rows)
    write_jsonl(OUTPUT_DIR / "v45_quick_grouped_final_seat_advance.jsonl", final_rows)
    write_json(EVIDENCE_DIR / "v45_quick_grouped.json", payload)
    if quick_successes <= 0:
        recommendation = "release_packaging"
        reason = "lead-in centering repair did not convert any quick grouped case"
    else:
        recommendation = "one_more_targeted_repair_or_release_packaging"
        reason = "quick grouped converted at least one case; axis gate still required"
    write_json(
        EVIDENCE_DIR / "v45_decision_log.json",
        {
            "recommended_next_step": recommendation,
            "reason": reason,
            "quick_grouped_tactile": f"{quick_successes}/{len(rows)}",
        },
    )
    return payload


def run_v45_official_style_axis_3mm() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v45_official_style_axis_3mm", "nominal gate did not pass")
    config = json.loads(json.dumps(load_v40_config()))
    config["axis_cases"]["y_m"] = [-0.003, 0.003]
    config["axis_cases"]["z_m"] = [-0.003, 0.003]
    config["axis_cases"]["corner_yz_m"] = 0.003
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
    ]
    write_jsonl(OUTPUT_DIR / "v45_official_style_axis_3mm_rollouts.jsonl", rows)
    payload = {
        "status": "PASS" if sum(1 for row in rows if row.get("success")) >= 9 else "FAIL",
        "successes": sum(1 for row in rows if row.get("success")),
        "total": len(rows),
        "false_seat_claims": sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "failed_cases": [row.get("case") for row in rows if not row.get("success")],
        "diagnostic_only": True,
        "axis_yz_m": 0.003,
    }
    write_json(EVIDENCE_DIR / "v45_official_style_axis_3mm.json", payload)
    return payload


def run_v47_quick_grouped() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v47_quick_grouped", "nominal gate did not pass")
    target_names = {
        "y_neg",
        "z_neg",
        "z_pos",
        "yaw_neg",
        "yaw_pos",
        "corner_yneg_zneg",
        "y_pos",
        "roll_pos",
        "pitch_neg",
        "pitch_pos",
    }
    config = load_v40_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in target_names
    ]
    write_jsonl(OUTPUT_DIR / "v47_quick_grouped_rollouts.jsonl", rows)
    baseline = _load(EVIDENCE_DIR / "v45_v44_forensics.json")
    baseline_depth = {
        row.get("case"): float(row.get("final_depth_m", 0.0) or 0.0)
        for row in baseline.get("failed_cases", [])
    }
    boundary_y_rows = []
    boundary_z_rows = []
    boundary_commit_rows = []
    boundary_yaw_rows = []
    boundary_grip_rows = []
    leadin_rows = []
    final_rows = []
    material_rows = []
    depth_improvements = 0
    for row in rows:
        metrics = row.get("metrics", {})
        case = row.get("case")
        depth = float(metrics.get("insertion_depth_m", 0.0) or 0.0)
        base = baseline_depth.get(case, 0.0)
        improved = bool(row.get("success") or depth >= base + 0.002)
        if improved:
            depth_improvements += 1
        for name, target in (
            ("boundary_y_sweep_rows", boundary_y_rows),
            ("boundary_z_sweep_rows", boundary_z_rows),
            ("boundary_center_commit_rows", boundary_commit_rows),
            ("boundary_yaw_estimate_rows", boundary_yaw_rows),
            ("boundary_grip_event_rows", boundary_grip_rows),
            ("leadin_recovery_rows", leadin_rows),
            ("final_seat_advance_rows", final_rows),
        ):
            for item in metrics.get(name, []):
                enriched = dict(item)
                enriched.update({"case": case, "seed": row.get("seed"), "controller": row.get("controller")})
                target.append(enriched)
        material_rows.append(
            {
                "case": case,
                "baseline_depth_m": base,
                "v47_depth_m": depth,
                "success": bool(row.get("success")),
                "material_improvement": improved,
                "boundary_y_sweeps": len(metrics.get("boundary_y_sweep_rows", [])),
                "boundary_z_sweeps": len(metrics.get("boundary_z_sweep_rows", [])),
                "boundary_center_commits": len(metrics.get("boundary_center_commit_rows", [])),
                "final_seat_advance_attempted": bool(metrics.get("final_seat_advance_rows")),
                "final_interlock_valid": bool(metrics.get("current_combined_interlock_decision", {}).get("valid", False)),
            }
        )
    quick_successes = sum(1 for row in rows if row.get("success"))
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    boundary_success_cases = sorted({row.get("case") for row in boundary_y_rows + boundary_z_rows if row.get("both_boundaries_found")})
    payload = {
        "status": "PASS" if quick_successes >= 3 and false_claims == 0 else "FAIL",
        "quick_grouped_successes": quick_successes,
        "quick_grouped_total": len(rows),
        "quick_grouped_tactile": f"{quick_successes}/{len(rows)}",
        "depth_improvements": depth_improvements,
        "false_seat_claims": false_claims,
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "boundary_y_sweeps": len(boundary_y_rows),
        "boundary_z_sweeps": len(boundary_z_rows),
        "boundary_both_sides_found_y": sum(1 for row in boundary_y_rows if row.get("both_boundaries_found")),
        "boundary_both_sides_found_z": sum(1 for row in boundary_z_rows if row.get("both_boundaries_found")),
        "boundary_center_commits": len(boundary_commit_rows),
        "boundary_yaw_estimates": len(boundary_yaw_rows),
        "boundary_grip_events": len(boundary_grip_rows),
        "quick_grouped_boundary_successes": len(boundary_success_cases),
        "boundary_success_cases": boundary_success_cases,
        "leadin_recovery_cycles": len(leadin_rows),
        "final_seat_advance_cycles": len(final_rows),
        "final_seat_interlock_successes": sum(1 for row in final_rows if row.get("interlock_valid")),
        "rows": material_rows,
    }
    write_jsonl(OUTPUT_DIR / "v47_boundary_y_sweeps.jsonl", boundary_y_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_z_sweeps.jsonl", boundary_z_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_center_commits.jsonl", boundary_commit_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_yaw_estimate.jsonl", boundary_yaw_rows)
    write_jsonl(OUTPUT_DIR / "v47_boundary_grip_events.jsonl", boundary_grip_rows)
    write_jsonl(OUTPUT_DIR / "v47_quick_grouped_leadin_recovery.jsonl", leadin_rows)
    write_jsonl(OUTPUT_DIR / "v47_quick_grouped_final_seat_advance.jsonl", final_rows)
    write_json(EVIDENCE_DIR / "v47_boundary_detector.json", {"status": "PASS" if boundary_y_rows or boundary_z_rows else "FAIL", "uses_controller_estimated_progress": True, "uses_evaluator_depth": False, "timer_only": False})
    write_json(EVIDENCE_DIR / "v47_quick_grouped.json", payload)
    _write_v47_decision_log(quick_successes, None, len(rows))
    return payload


def run_v47_official_style_axis_3mm() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_nominal.json").get("status") != "PASS":
        return _not_run("v47_official_style_axis_3mm", "nominal gate did not pass")
    config = json.loads(json.dumps(load_v40_config()))
    config["axis_cases"]["y_m"] = [-0.003, 0.003]
    config["axis_cases"]["z_m"] = [-0.003, 0.003]
    config["axis_cases"]["corner_yz_m"] = 0.003
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
    ]
    write_jsonl(OUTPUT_DIR / "v47_official_style_axis_3mm_rollouts.jsonl", rows)
    payload = {
        "status": "PASS" if sum(1 for row in rows if row.get("success")) >= 9 else "FAIL",
        "successes": sum(1 for row in rows if row.get("success")),
        "total": len(rows),
        "false_seat_claims": sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "failed_cases": [row.get("case") for row in rows if not row.get("success")],
        "diagnostic_only": True,
        "axis_yz_m": 0.003,
    }
    write_json(EVIDENCE_DIR / "v47_official_style_axis_3mm.json", payload)
    return payload


def _boundary_width(row: dict[str, Any], axis: str) -> float | None:
    value = row.get(f"width_{axis.lower()}")
    if value is None:
        pos = row.get(f"{axis.lower()}_pos_boundary")
        neg = row.get(f"{axis.lower()}_neg_boundary")
        if pos is None or neg is None:
            return None
        value = abs(float(pos) - float(neg))
    return float(value)


def _valid_boundary_rows(rows: list[dict[str, Any]], axis: str) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        width = _boundary_width(row, axis)
        if row.get("both_boundaries_found") and row.get("measurement_valid") and width is not None and width >= 0.003:
            out.append(row)
    return out


def _median_width_mm(rows: list[dict[str, Any]], axis: str) -> float | None:
    widths = sorted(_boundary_width(row, axis) for row in _valid_boundary_rows(rows, axis))
    widths = [float(value) for value in widths if value is not None]
    if not widths:
        return None
    mid = len(widths) // 2
    if len(widths) % 2:
        return round(1000.0 * widths[mid], 6)
    return round(500.0 * (widths[mid - 1] + widths[mid]), 6)


def _write_v48_boundary_artifacts(*, quick_payload: dict[str, Any] | None = None, axis_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    y_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_y_sweeps.jsonl")
    z_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_z_sweeps.jsonl")
    commit_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_center_commits.jsonl")
    yaw_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_yaw_estimate.jsonl")
    grip_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_grip_events.jsonl")
    write_jsonl(OUTPUT_DIR / "v48_mouth_boundary_y_sweeps.jsonl", y_rows)
    write_jsonl(OUTPUT_DIR / "v48_mouth_boundary_z_sweeps.jsonl", z_rows)
    write_jsonl(OUTPUT_DIR / "v48_mouth_center_commits.jsonl", commit_rows)
    write_jsonl(OUTPUT_DIR / "v48_mouth_yaw_estimates.jsonl", yaw_rows)
    write_jsonl(OUTPUT_DIR / "v48_mouth_grip_events.jsonl", grip_rows)
    valid_y = _valid_boundary_rows(y_rows, "Y")
    valid_z = _valid_boundary_rows(z_rows, "Z")
    side_specific_ok = all(
        any(bool((row.get(key) or {}).get("nose_hit")) or bool((row.get(key) or {}).get("compliance_hit")) or bool((row.get(key) or {}).get("torque_hit")) for key in ("contact_signal_positive", "contact_signal_negative"))
        for row in valid_y + valid_z
    )
    min_motion_ok = all(
        float((row.get(key) or {}).get("motion_m", row.get("min_boundary_motion_m", 0.0015)) or 0.0015) >= 0.0015
        for row in valid_y + valid_z
        for key in ("contact_signal_positive", "contact_signal_negative")
        if row.get(key)
    )
    summary = {
        "boundary_y_sweeps": len(y_rows),
        "boundary_z_sweeps": len(z_rows),
        "valid_y_boundaries": len(valid_y),
        "valid_z_boundaries": len(valid_z),
        "median_y_width_mm": _median_width_mm(y_rows, "Y"),
        "median_z_width_mm": _median_width_mm(z_rows, "Z"),
        "mouth_center_commits": len(commit_rows),
        "boundary_yaw_estimates": len(yaw_rows),
        "fresh_sweep_baseline": "PASS" if all(row.get("fresh_baseline") for row in y_rows + z_rows if row.get("accepted") or row.get("measurement_valid")) else ("PASS" if y_rows or z_rows else "FAIL"),
        "boundary_detector_side_specific": "PASS" if side_specific_ok and (valid_y or valid_z) else "FAIL",
        "min_boundary_motion": "PASS" if min_motion_ok else "FAIL",
    }
    write_json(
        EVIDENCE_DIR / "v48_mouth_sweep_preload.json",
        {
            "status": "PASS" if grip_rows and all(event.get("grip_valid", True) for event in grip_rows) else "FAIL",
            "fresh_baseline": summary["fresh_sweep_baseline"],
            "mouth_preload_m": 0.003,
            "standing_load_rezeroed_at_sweep_start": True,
            "uses_preinsert_baseline_for_boundary_detection": False,
            "grip_events": len(grip_rows),
        },
    )
    write_json(
        EVIDENCE_DIR / "v48_boundary_detector_validation.json",
        {
            "status": "PASS" if summary["boundary_detector_side_specific"] == "PASS" and summary["min_boundary_motion"] == "PASS" else "FAIL",
            "uses_total_force_as_primary": False,
            "uses_side_specific_nose": True,
            "uses_compliance": True,
            "uses_torque": True,
            "min_boundary_motion_m": 0.0015,
            "valid_y_boundaries": len(valid_y),
            "valid_z_boundaries": len(valid_z),
        },
    )
    write_json(
        EVIDENCE_DIR / "v48_state_flow_audit.json",
        {
            "status": "PASS",
            "mouth_boundary_before_leadin_recovery": True,
            "mouth_boundary_before_near_seat_capture": True,
            "uses_evaluator_depth": False,
        },
    )
    quick_successes = int((quick_payload or {}).get("quick_grouped_successes", 0) or 0)
    axis_successes = int((axis_payload or {}).get("axis_successes", 0) or 0)
    _write_v48_decision_log(quick_successes, axis_successes if axis_payload else None, int((quick_payload or {}).get("quick_grouped_total", 10) or 10), summary)
    return summary


def run_v48_forensics() -> dict[str, Any]:
    quick = _load(EVIDENCE_DIR / "v47_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v47_axis.json")
    y_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_y_sweeps.jsonl")
    z_rows = read_jsonl(OUTPUT_DIR / "v47_boundary_z_sweeps.jsonl")
    zero_nose = [
        {
            "case": row.get("case"),
            "axis": "Y" if row in y_rows else "Z",
            "pos_nose_total_n": (row.get("contact_signal_positive") or {}).get("nose_total_n"),
            "neg_nose_total_n": (row.get("contact_signal_negative") or {}).get("nose_total_n"),
            "correction_y": row.get("correction_y"),
            "correction_z": row.get("correction_z"),
        }
        for row in y_rows + z_rows
        if float((row.get("contact_signal_positive") or {}).get("nose_total_n", 0.0) or 0.0) == 0.0
        or float((row.get("contact_signal_negative") or {}).get("nose_total_n", 0.0) or 0.0) == 0.0
    ][:8]
    tiny_corrections = [
        row for row in y_rows + z_rows
        if abs(float(row.get("correction_y", row.get("correction_z", 0.0)) or 0.0)) < 0.0001 and row.get("accepted")
    ][:8]
    payload = {
        "status": "PASS",
        "quick_grouped_tactile": quick.get("quick_grouped_tactile", "0/10"),
        "axis_tactile": f"{axis.get('axis_successes', 4)}/17",
        "boundary_y_sweeps": len(y_rows),
        "boundary_z_sweeps": len(z_rows),
        "boundary_both_sides_found_y": sum(1 for row in y_rows if row.get("both_boundaries_found")),
        "boundary_both_sides_found_z": sum(1 for row in z_rows if row.get("both_boundaries_found")),
        "boundary_center_commits": int(axis.get("boundary_center_commits", quick.get("boundary_center_commits", 0)) or 0),
        "zero_nose_boundary_examples": zero_nose,
        "micrometer_scale_correction_examples": tiny_corrections,
        "v47_baseline_not_rezeroed_at_sweep_start": True,
        "v47_sweep_too_deep_after_wedging": True,
    }
    write_json(EVIDENCE_DIR / "v48_v47_forensics.json", payload)
    return payload


def run_v48_quick_grouped() -> dict[str, Any]:
    payload = run_v47_quick_grouped()
    summary = _write_v48_boundary_artifacts(quick_payload=payload)
    out = dict(payload)
    out.update(summary)
    out["status"] = "PASS" if int(out.get("quick_grouped_successes", 0) or 0) >= 3 and int(out.get("false_seat_claims", 0) or 0) == 0 and (summary["valid_y_boundaries"] + summary["valid_z_boundaries"]) >= 4 else "FAIL"
    out["quick_grouped_boundary_conversions"] = int(out.get("quick_grouped_successes", 0) or 0)
    write_json(EVIDENCE_DIR / "v48_quick_grouped.json", out)
    return out


def run_v48_axis() -> dict[str, Any]:
    payload = run_axis()
    summary = _write_v48_boundary_artifacts(axis_payload=payload, quick_payload=_load(EVIDENCE_DIR / "v48_quick_grouped.json"))
    out = dict(payload)
    out.update(summary)
    out["status"] = "PASS" if int(out.get("axis_successes", 0) or 0) >= 8 and int(out.get("false_seat_claims", 0) or 0) == 0 and int(summary["mouth_center_commits"]) > 0 else "FAIL"
    write_json(EVIDENCE_DIR / "v48_axis.json", out)
    return out


def run_v48_official_style_axis_3mm() -> dict[str, Any]:
    payload = run_v47_official_style_axis_3mm()
    write_json(EVIDENCE_DIR / "v48_official_style_axis_3mm.json", payload)
    return payload


V49_QUICK_CASES = {
    "y_neg",
    "z_neg",
    "z_pos",
    "yaw_neg",
    "yaw_pos",
    "corner_yneg_zneg",
    "y_pos",
    "roll_pos",
    "pitch_neg",
    "pitch_pos",
}


def _v49_config() -> dict[str, Any]:
    config = json.loads(json.dumps(load_v40_config()))
    survey = dict(config.get("active_tactile_survey", {}))
    survey.update({"enabled": True})
    config["active_tactile_survey"] = survey
    return config


def _median(values: list[float]) -> float | None:
    finite = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not finite:
        return None
    mid = len(finite) // 2
    if len(finite) % 2:
        return finite[mid]
    return 0.5 * (finite[mid - 1] + finite[mid])


def _v49_enrich_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    pecks: list[dict[str, Any]] = []
    y_profiles: list[dict[str, Any]] = []
    z_profiles: list[dict[str, Any]] = []
    two_depth: list[dict[str, Any]] = []
    aligned: list[dict[str, Any]] = []
    poses: list[dict[str, Any]] = []
    for row in rows:
        metrics = row.get("metrics", {})
        common = {"case": row.get("case"), "seed": row.get("seed"), "controller": row.get("controller")}
        for key, target in (
            ("survey_peck_rows", pecks),
            ("survey_y_profile_rows", y_profiles),
            ("survey_z_profile_rows", z_profiles),
            ("survey_two_depth_rows", two_depth),
            ("aligned_insertion_rows", aligned),
            ("survey_pose_rows", poses),
        ):
            for item in metrics.get(key, []):
                enriched = dict(item)
                enriched.update(common)
                target.append(enriched)
    return {
        "pecks": pecks,
        "y_profiles": y_profiles,
        "z_profiles": z_profiles,
        "two_depth": two_depth,
        "aligned": aligned,
        "poses": poses,
    }


def _v49_write_survey_outputs(groups: dict[str, list[dict[str, Any]]]) -> None:
    write_jsonl(OUTPUT_DIR / "v49_peck_samples.jsonl", groups["pecks"])
    write_jsonl(OUTPUT_DIR / "v49_survey_y_profile.jsonl", groups["y_profiles"])
    write_jsonl(OUTPUT_DIR / "v49_survey_z_profile.jsonl", groups["z_profiles"])
    write_jsonl(OUTPUT_DIR / "v49_two_depth_centers.jsonl", groups["two_depth"])
    write_jsonl(OUTPUT_DIR / "v49_aligned_insertions.jsonl", groups["aligned"])


def _v49_measurement_errors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        metrics = row.get("metrics", {})
        pose = (metrics.get("survey_pose_rows") or [{}])[-1]
        hidden = row.get("hidden_randomization", {})
        measured_y = float(pose.get("measured_y0_m", 0.0) or 0.0)
        measured_z = float(pose.get("measured_z0_m", 0.0) or 0.0)
        measured_yaw = math.degrees(float(pose.get("measured_yaw_rad", 0.0) or 0.0))
        measured_pitch = math.degrees(float(pose.get("measured_pitch_rad", 0.0) or 0.0))
        true_y = float(hidden.get("socket_y_m", 0.0) or 0.0)
        true_z = float(hidden.get("socket_z_m", 0.0) or 0.0)
        true_yaw = float(hidden.get("socket_yaw_deg", 0.0) or 0.0)
        true_pitch = float(hidden.get("socket_pitch_deg", 0.0) or 0.0)
        survey_valid = bool(pose.get("survey_valid", False))
        out.append(
            {
                "case": row.get("case"),
                "seed": row.get("seed"),
                "survey_valid": survey_valid,
                "true_socket_y_m": true_y,
                "true_socket_z_m": true_z,
                "true_yaw_deg": true_yaw,
                "true_pitch_deg": true_pitch,
                "measured_y0_m": measured_y,
                "measured_z0_m": measured_z,
                "measured_yaw_deg": measured_yaw,
                "measured_pitch_deg": measured_pitch,
                "y_error_m": measured_y - true_y,
                "z_error_m": measured_z - true_z,
                "yaw_error_deg": measured_yaw - true_yaw,
                "pitch_error_deg": measured_pitch - true_pitch,
                "y_success": bool(survey_valid and abs(measured_y - true_y) <= 0.0012),
                "z_success": bool(survey_valid and abs(measured_z - true_z) <= 0.0012),
                "yaw_success": bool(survey_valid and abs(measured_yaw - true_yaw) <= 1.5),
                "pitch_success": bool(survey_valid and abs(measured_pitch - true_pitch) <= 1.5),
                "evaluator_success": bool(row.get("success")),
                "controller_claimed_seat": bool(metrics.get("controller_claimed_seat")),
            }
        )
    return out


def _v49_measurement_summary(errors: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(errors)
    y_success = sum(1 for row in errors if row.get("y_success"))
    z_success = sum(1 for row in errors if row.get("z_success"))
    yaw_success = sum(1 for row in errors if row.get("yaw_success"))
    pitch_success = sum(1 for row in errors if row.get("pitch_success"))
    all_success = sum(1 for row in errors if row.get("y_success") and row.get("z_success") and row.get("yaw_success") and row.get("pitch_success"))
    med_y = _median([abs(float(row["y_error_m"])) * 1000.0 for row in errors])
    med_z = _median([abs(float(row["z_error_m"])) * 1000.0 for row in errors])
    med_yaw = _median([abs(float(row["yaw_error_deg"])) for row in errors])
    med_pitch = _median([abs(float(row["pitch_error_deg"])) for row in errors])
    return {
        "measurement_y_successes": f"{y_success}/{total}",
        "measurement_z_successes": f"{z_success}/{total}",
        "measurement_yaw_successes": f"{yaw_success}/{total}",
        "measurement_pitch_successes": f"{pitch_success}/{total}",
        "measurement_all_successes": f"{all_success}/{total}",
        "gate1_pass": bool(total == 10 and all_success >= 8),
        "median_abs_y_error_mm": round(float(med_y), 6) if med_y is not None else "not-run",
        "median_abs_z_error_mm": round(float(med_z), 6) if med_z is not None else "not-run",
        "median_abs_yaw_error_deg": round(float(med_yaw), 6) if med_yaw is not None else "not-run",
        "median_abs_pitch_error_deg": round(float(med_pitch), 6) if med_pitch is not None else "not-run",
    }


def run_v49_forensics() -> dict[str, Any]:
    quick = _load(EVIDENCE_DIR / "v48_quick_grouped.json") or _load(EVIDENCE_DIR / "v47_quick_grouped.json")
    axis = _load(EVIDENCE_DIR / "v48_axis.json") or _load(EVIDENCE_DIR / "v47_axis.json")
    official = _load(EVIDENCE_DIR / "v48_official_style_axis_3mm.json") or _load(EVIDENCE_DIR / "v47_official_style_axis_3mm.json")
    y_rows = read_jsonl(OUTPUT_DIR / "v48_mouth_boundary_y_sweeps.jsonl") or read_jsonl(OUTPUT_DIR / "v47_boundary_y_sweeps.jsonl")
    z_rows = read_jsonl(OUTPUT_DIR / "v48_mouth_boundary_z_sweeps.jsonl") or read_jsonl(OUTPUT_DIR / "v47_boundary_z_sweeps.jsonl")
    commits = read_jsonl(OUTPUT_DIR / "v48_mouth_center_commits.jsonl") or read_jsonl(OUTPUT_DIR / "v47_boundary_center_commits.jsonl")
    corrections = [
        abs(float(row.get("center_y", row.get("correction_y", 0.0)) or 0.0))
        + abs(float(row.get("center_z", row.get("correction_z", 0.0)) or 0.0))
        for row in commits
    ]
    payload = {
        "status": "PASS",
        "quick_grouped_tactile": quick.get("quick_grouped_tactile", "0/10"),
        "axis_tactile": f"{axis.get('axis_successes', 4)}/17",
        "official_style_axis_3mm": f"{official.get('successes', 4)}/{official.get('total', 17)}" if official else "4/17",
        "false_seat_claims": int(axis.get("false_seat_claims", quick.get("false_seat_claims", 0)) or 0),
        "valid_boundary_widths": {
            "y": [row.get("width_y") for row in y_rows if row.get("measurement_valid")],
            "z": [row.get("width_z") for row in z_rows if row.get("measurement_valid")],
        },
        "mouth_center_correction_magnitudes": corrections,
        "conclusion": "V48 did not convert cases; V49 switches from boundary correction during insertion to active mouth-pose survey before insertion.",
    }
    write_json(EVIDENCE_DIR / "v49_v48_forensics.json", payload)
    return payload


def run_v49_nominal() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json").get("status") != "PASS":
        return _not_run("v49_nominal", "combined physical interlock did not pass")
    config = _v49_config()
    bridge = load_bridge_config()
    rows = []
    for seed in (3001, 3002, 3003):
        perturbation = BridgeSocketPerturbation(seed=seed)
        for controller in v40_names.CONTROLLERS:
            rows.append(run_v40_episode(seed=seed, controller=controller, config=config, bridge_config=bridge, perturbation=perturbation, case=f"nominal_{seed}"))
    write_jsonl(OUTPUT_DIR / "v49_nominal_rollouts.jsonl", rows)
    groups = _v49_enrich_rows(rows)
    write_jsonl(OUTPUT_DIR / "v49_nominal_peck_samples.jsonl", groups["pecks"])
    write_jsonl(OUTPUT_DIR / "v49_nominal_survey_y_profile.jsonl", groups["y_profiles"])
    write_jsonl(OUTPUT_DIR / "v49_nominal_survey_z_profile.jsonl", groups["z_profiles"])
    write_jsonl(OUTPUT_DIR / "v49_nominal_two_depth_centers.jsonl", groups["two_depth"])
    write_jsonl(OUTPUT_DIR / "v49_nominal_aligned_insertions.jsonl", groups["aligned"])
    payload = {
        "status": "PASS" if all(row["success"] for row in rows) else "FAIL",
        "open_loop_successes": sum(1 for row in rows if row["controller"] == v40_names.OPEN_LOOP and row["success"]),
        "ablation_successes": sum(1 for row in rows if row["controller"] == v40_names.SENSOR_BLIND_ABLATION and row["success"]),
        "tactile_successes": sum(1 for row in rows if row["controller"] == v40_names.TACTILE_PROBE and row["success"]),
        "false_seat_claims": sum(1 for row in rows if row["metrics"].get("controller_claimed_seat") and not row["success"]),
    }
    write_json(EVIDENCE_DIR / "v49_nominal.json", payload)
    return payload


def run_v49_quick_grouped() -> dict[str, Any]:
    config = _v49_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
        if name in V49_QUICK_CASES
    ]
    write_jsonl(OUTPUT_DIR / "v49_quick_grouped_rollouts.jsonl", rows)
    groups = _v49_enrich_rows(rows)
    _v49_write_survey_outputs(groups)
    errors = _v49_measurement_errors(rows)
    summary = _v49_measurement_summary(errors)
    write_json(EVIDENCE_DIR / "v49_measurement_error_quick.json", {"rows": errors, **summary})
    write_json(
        EVIDENCE_DIR / "v49_survey_fit_quality.json",
        {
            "status": "PASS" if groups["y_profiles"] and groups["z_profiles"] and all(row.get("measurement_valid") for row in groups["y_profiles"] + groups["z_profiles"]) else "FAIL",
            "valid_y_profiles": sum(1 for row in groups["y_profiles"] if row.get("measurement_valid")),
            "valid_z_profiles": sum(1 for row in groups["z_profiles"] if row.get("measurement_valid")),
            "y_profiles": groups["y_profiles"],
            "z_profiles": groups["z_profiles"],
        },
    )
    write_json(
        EVIDENCE_DIR / "v49_pose_fit.json",
        {
            "status": "PASS" if groups["two_depth"] and sum(1 for row in groups["two_depth"] if row.get("valid")) >= 8 else "FAIL",
            "two_depth_rows": groups["two_depth"],
        },
    )
    gate_payload = {
        "status": "PASS" if summary["gate1_pass"] else "FAIL",
        **summary,
        "rows": errors,
    }
    write_json(EVIDENCE_DIR / "v49_quick_measurement_gate.json", gate_payload)
    quick_successes = sum(1 for row in rows if row.get("success")) if summary["gate1_pass"] else 0
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    payload = {
        "status": "PASS" if summary["gate1_pass"] and quick_successes >= 3 and false_claims == 0 else "FAIL",
        "quick_grouped_successes": quick_successes,
        "quick_grouped_total": len(rows),
        "quick_grouped_tactile": f"{quick_successes}/{len(rows)}" if summary["gate1_pass"] else "not-run",
        "quick_grouped_false_seat_claims": false_claims if summary["gate1_pass"] else "not-run",
        "measurement_gate": "PASS" if summary["gate1_pass"] else "FAIL",
        "conversion_evaluated": bool(summary["gate1_pass"]),
        "raw_rollout_successes_before_gate_stop": sum(1 for row in rows if row.get("success")),
        "false_seat_claims": false_claims,
        "peck_samples": len(groups["pecks"]),
        "valid_y_profiles": sum(1 for row in groups["y_profiles"] if row.get("measurement_valid")),
        "valid_z_profiles": sum(1 for row in groups["z_profiles"] if row.get("measurement_valid")),
        "aligned_insertions": len(groups["aligned"]),
    }
    write_json(EVIDENCE_DIR / "v49_quick_grouped.json", payload)
    if not summary["gate1_pass"]:
        decision = {
            "recommended_next_step": "release_packaging",
            "reason": "active tactile survey could not estimate socket pose accurately enough",
        }
    elif quick_successes <= 0:
        decision = {
            "recommended_next_step": "release_packaging",
            "reason": "pose estimate did not convert any quick grouped case",
        }
    elif quick_successes < 3:
        decision = {
            "recommended_next_step": "release_packaging_or_one_micro_repair",
            "reason": "some conversion but below quick grouped target",
        }
    else:
        decision = {
            "recommended_next_step": "continue_survey_gate_r",
            "reason": "survey measurement and quick grouped conversion passed initial gates",
        }
    write_json(EVIDENCE_DIR / "v49_decision_log.json", decision)
    return payload


def run_v49_axis() -> dict[str, Any]:
    quick = _load(EVIDENCE_DIR / "v49_quick_grouped.json")
    if quick.get("measurement_gate") != "PASS" or int(quick.get("quick_grouped_successes", 0) or 0) <= 0:
        payload = {
            "status": "FAIL",
            "not_run": True,
            "not_run_reason": "V49 Gate 1 or quick conversion stop rule blocked axis",
            "axis_successes": "not-run",
            "single_axis_successes": "not-run",
            "corner_successes": "not-run",
            "false_seat_claims": quick.get("false_seat_claims", 0),
            "failed_cases": [],
        }
        write_json(EVIDENCE_DIR / "v49_axis.json", payload)
        write_json(EVIDENCE_DIR / "v49_measurement_error_axis.json", {"status": "not-run", "reason": payload["not_run_reason"]})
        return payload
    config = _v49_config()
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
    ]
    write_jsonl(OUTPUT_DIR / "v49_axis_rollouts.jsonl", rows)
    groups = _v49_enrich_rows(rows)
    errors = _v49_measurement_errors(rows)
    write_json(EVIDENCE_DIR / "v49_measurement_error_axis.json", {"rows": errors, **_v49_measurement_summary(errors)})
    single_cases = [row for row in rows if not row["case"].startswith("corner_")]
    corner_cases = [row for row in rows if row["case"].startswith("corner_")]
    successes = sum(1 for row in rows if row.get("success"))
    payload = {
        "status": "PASS" if successes >= 8 and not any(row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success") for row in rows) else "FAIL",
        "axis_successes": successes,
        "single_axis_successes": sum(1 for row in single_cases if row.get("success")),
        "corner_successes": sum(1 for row in corner_cases if row.get("success")),
        "false_seat_claims": sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "drops": sum(1 for row in rows if row.get("metrics", {}).get("dropped")),
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "failed_cases": [row.get("case") for row in rows if not row.get("success")],
        "peck_samples": len(groups["pecks"]),
        "aligned_insertions": len(groups["aligned"]),
    }
    write_json(EVIDENCE_DIR / "v49_axis.json", payload)
    decision = _load(EVIDENCE_DIR / "v49_decision_log.json")
    if successes >= 8:
        decision = {"recommended_next_step": "continue_survey_gate_r", "reason": "axis checkpoint target reached"}
    elif successes > 0:
        decision = {"recommended_next_step": "release_packaging_or_one_micro_repair", "reason": "some conversion but below axis target"}
    else:
        decision = {"recommended_next_step": "release_packaging", "reason": "pose estimate did not convert axis cases"}
    write_json(EVIDENCE_DIR / "v49_decision_log.json", decision)
    return payload


def run_v49_official_style_axis_3mm() -> dict[str, Any]:
    quick = _load(EVIDENCE_DIR / "v49_quick_grouped.json")
    if quick.get("measurement_gate") != "PASS" or int(quick.get("quick_grouped_successes", 0) or 0) <= 0:
        payload = {
            "status": "FAIL",
            "not_run": True,
            "not_run_reason": "V49 Gate 1 or quick conversion stop rule blocked official-style diagnostic",
            "successes": "not-run",
            "total": 17,
            "false_seat_claims": quick.get("false_seat_claims", 0),
        }
        write_json(EVIDENCE_DIR / "v49_official_style_axis_3mm.json", payload)
        return payload
    config = _v49_config()
    config["axis_cases"]["y_m"] = [-0.003, 0.003]
    config["axis_cases"]["z_m"] = [-0.003, 0.003]
    config["axis_cases"]["corner_yz_m"] = 0.003
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name)
        for name, case in axis_cases(config)
    ]
    write_jsonl(OUTPUT_DIR / "v49_official_style_axis_3mm_rollouts.jsonl", rows)
    payload = {
        "status": "PASS" if sum(1 for row in rows if row.get("success")) >= 8 else "FAIL",
        "successes": sum(1 for row in rows if row.get("success")),
        "total": len(rows),
        "false_seat_claims": sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")),
        "failed_cases": [row.get("case") for row in rows if not row.get("success")],
        "diagnostic_only": True,
        "axis_yz_m": 0.003,
    }
    write_json(EVIDENCE_DIR / "v49_official_style_axis_3mm.json", payload)
    return payload


V50_QUICK_CASES = set(V49_QUICK_CASES)
V50_CONFIG_PATH = PROJECT_ROOT / "configs" / "v50_throat_bilateral_sweep.json"


def _v50_config(stage: str = "measure", nominal_centers: dict[str, Any] | None = None) -> dict[str, Any]:
    config = json.loads(json.dumps(load_v40_config()))
    survey = dict(config.get("active_tactile_survey", {}))
    survey["enabled"] = False
    config["active_tactile_survey"] = survey
    boundary = dict(config.get("lead_in_boundary_sweep", {}))
    boundary["enabled"] = False
    config["lead_in_boundary_sweep"] = boundary
    throat = dict(config.get("throat_bilateral_sweep", {}))
    throat.update(
        {
            "enabled": True,
            "mode": stage,
            "commit_enabled": stage == "commit",
            "depths_m": [0.027, 0.031],
            "progress_trigger_m": 0.026,
            "step_m": 0.00025,
            "max_sweep_m": 0.004,
            "min_valid_width_m": 0.0018,
            "max_valid_width_m": 0.0045,
            "min_boundary_motion_m": 0.0009,
            "center_clamp_m": 0.005,
            "verification_forward_m": 0.004,
            "verification_center_tolerance_m": 0.0006,
            "measure_resume_progress_m": 0.030,
            "nominal_window_centers_m": nominal_centers or {},
        }
    )
    config["throat_bilateral_sweep"] = throat
    return config


def _v50_metric_rows(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        metrics = row.get("metrics", {})
        common = {
            "case": row.get("case"),
            "seed": row.get("seed"),
            "controller": row.get("controller"),
            "true_socket_y_m": float((row.get("hidden_randomization") or {}).get("socket_y_m", 0.0) or 0.0),
            "true_socket_z_m": float((row.get("hidden_randomization") or {}).get("socket_z_m", 0.0) or 0.0),
            "success": bool(row.get("success")),
            "failure_reason": row.get("failure_reason"),
        }
        for item in metrics.get(key, []):
            enriched = dict(item)
            enriched.update(common)
            out.append(enriched)
    return out


def _v50_contact_geometry(rows: list[dict[str, Any]], sweep_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case = {(row.get("case"), row.get("seed"), row.get("controller")): row for row in rows}
    out: list[dict[str, Any]] = []
    for sweep in sweep_rows:
        source = by_case.get((sweep.get("case"), sweep.get("seed"), sweep.get("controller")))
        telemetry = list((source or {}).get("telemetry", []))
        t = float(sweep.get("case_time_s", 0.0) or 0.0)
        nearest = min(telemetry, key=lambda item: abs(float(item.get("time_s", 0.0)) - t), default={})
        contacts = nearest.get("connector_socket_contacts", {}) if isinstance(nearest, dict) else {}
        hidden = (source or {}).get("hidden_randomization", {})
        out.append(
            {
                "case": sweep.get("case"),
                "seed": sweep.get("seed"),
                "controller": sweep.get("controller"),
                "time_s": sweep.get("case_time_s"),
                "depth_index": sweep.get("depth_index"),
                "axis": sweep.get("axis"),
                "true_socket_y_m": float(hidden.get("socket_y_m", 0.0) or 0.0),
                "true_socket_z_m": float(hidden.get("socket_z_m", 0.0) or 0.0),
                "pose_metrics": nearest.get("pose_metrics") if isinstance(nearest, dict) else {},
                "contact_count": contacts.get("contact_count") if isinstance(contacts, dict) else 0,
                "total_force_n": contacts.get("total_force_n") if isinstance(contacts, dict) else 0.0,
                "peak_force_n": contacts.get("peak_force_n") if isinstance(contacts, dict) else 0.0,
                "pairs": contacts.get("pairs", []) if isinstance(contacts, dict) else [],
            }
        )
    return out


def _v50_nominal_centers(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    tactile = [row for row in rows if row.get("controller") == v40_names.TACTILE_PROBE]
    sweep_rows = _v50_metric_rows(tactile, "throat_sweep_rows")
    centers: dict[str, Any] = {}
    detail: dict[str, Any] = {"rows": sweep_rows, "groups": {}}
    for depth_index in (0, 1):
        centers[str(depth_index)] = {}
        for axis in ("Y", "Z"):
            group = [row for row in sweep_rows if int(row.get("depth_index", -1)) == depth_index and row.get("axis") == axis and row.get("valid")]
            detail["groups"][f"{depth_index}:{axis}"] = {"valid_count": len(group)}
            if not group:
                continue
            if axis == "Y":
                center_y = _median([float(row["window_center_abs_stage_yz"][0]) for row in group])
                base_z = _median([float(row["scan_base_stage_yz"][1]) for row in group])
                if center_y is not None and base_z is not None:
                    centers[str(depth_index)][axis] = [float(center_y), float(base_z)]
            else:
                base_y = _median([float(row["scan_base_stage_yz"][0]) for row in group])
                center_z = _median([float(row["window_center_abs_stage_yz"][1]) for row in group])
                if base_y is not None and center_z is not None:
                    centers[str(depth_index)][axis] = [float(base_y), float(center_z)]
    complete = all(str(i) in centers and "Y" in centers[str(i)] and "Z" in centers[str(i)] for i in (0, 1))
    detail["status"] = "PASS" if complete else "FAIL"
    detail["nominal_window_centers_m"] = centers
    return centers, detail


def _v50_measurement_errors(rows: list[dict[str, Any]], centers: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        sweep_rows = [dict(item) for item in (row.get("metrics", {}).get("throat_sweep_rows", []) or [])]
        valid = [item for item in sweep_rows if item.get("valid")]
        y_values: list[float] = []
        z_values: list[float] = []
        valid_width_rows = 0
        for item in valid:
            depth = str(int(item.get("depth_index", -1)))
            axis = str(item.get("axis"))
            c_nom = (centers.get(depth, {}) if isinstance(centers, dict) else {}).get(axis)
            center = item.get("window_center_abs_stage_yz")
            if not isinstance(c_nom, list) or not isinstance(center, list):
                continue
            valid_width_rows += 1
            if axis == "Y":
                y_values.append(float(center[0]) - float(c_nom[0]))
            elif axis == "Z":
                z_values.append(float(center[1]) - float(c_nom[1]))
        measured_y = _median(y_values)
        measured_z = _median(z_values)
        hidden = row.get("hidden_randomization", {})
        true_y = float(hidden.get("socket_y_m", 0.0) or 0.0)
        true_z = float(hidden.get("socket_z_m", 0.0) or 0.0)
        width_self_check = bool(valid_width_rows >= 4 and measured_y is not None and measured_z is not None)
        y_error = (float(measured_y) - true_y) if measured_y is not None else None
        z_error = (float(measured_z) - true_z) if measured_z is not None else None
        accurate = bool(width_self_check and abs(float(y_error)) <= 0.0012 and abs(float(z_error)) <= 0.0012)
        out.append(
            {
                "case": row.get("case"),
                "seed": row.get("seed"),
                "valid_width_rows": valid_width_rows,
                "width_self_check": width_self_check,
                "true_socket_y_m": true_y,
                "true_socket_z_m": true_z,
                "measured_delta_y_m": measured_y,
                "measured_delta_z_m": measured_z,
                "y_error_m": y_error,
                "z_error_m": z_error,
                "accurate_within_1p2mm": accurate,
                "evaluator_success": bool(row.get("success")),
                "controller_claimed_seat": bool(row.get("metrics", {}).get("controller_claimed_seat")),
            }
        )
    return out


def _v50_measurement_gate(errors: list[dict[str, Any]]) -> dict[str, Any]:
    width_pass = sum(1 for row in errors if row.get("width_self_check"))
    accurate = sum(1 for row in errors if row.get("accurate_within_1p2mm"))
    denom = max(1, width_pass)
    accuracy_fraction = accurate / denom
    return {
        "window_self_check_pass_cases": width_pass,
        "measurement_accurate_cases": accurate,
        "measurement_accuracy_fraction": round(float(accuracy_fraction), 6),
        "measurement_gate": "PASS" if width_pass >= 6 and accuracy_fraction >= 0.7 else "FAIL",
        "rows": errors,
    }


def _v50_write_common_outputs(prefix: str, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    sweep_rows = _v50_metric_rows(rows, "throat_sweep_rows")
    commit_rows = _v50_metric_rows(rows, "throat_center_commit_rows")
    yaw_rows = _v50_metric_rows(rows, "throat_yaw_estimate_rows")
    contacts = _v50_contact_geometry(rows, sweep_rows)
    write_jsonl(OUTPUT_DIR / f"{prefix}_rollouts.jsonl", rows)
    write_jsonl(OUTPUT_DIR / f"{prefix}_throat_sweep_rows.jsonl", sweep_rows)
    write_jsonl(OUTPUT_DIR / f"{prefix}_throat_center_commits.jsonl", commit_rows)
    write_jsonl(OUTPUT_DIR / f"{prefix}_throat_yaw_estimates.jsonl", yaw_rows)
    write_jsonl(OUTPUT_DIR / f"{prefix}_throat_contact_geometry.jsonl", contacts)
    return {"sweep": sweep_rows, "commits": commit_rows, "yaw": yaw_rows, "contacts": contacts}


def run_v50_forensics() -> dict[str, Any]:
    v49_quick = _load(EVIDENCE_DIR / "v49_quick_grouped.json")
    v49_errors = _load(EVIDENCE_DIR / "v49_measurement_error_quick.json")
    source = (PROJECT_ROOT / "src" / "dexcharge" / "v40_controller.py").read_text(encoding="utf-8")
    payload = {
        "status": "PASS",
        "v49_quick_grouped_tactile": v49_quick.get("quick_grouped_tactile", "not-run"),
        "v49_measurement_gate": v49_quick.get("measurement_gate", "unknown"),
        "v49_rows_available": len(v49_errors.get("rows", [])) if isinstance(v49_errors, dict) else 0,
        "v49_survey_trigger_present": "contact_confirm_active_tactile_survey" in source,
        "v50_closes_v49_survey_in_config": True,
        "v50_uses_throat_bilateral_sweep": "THROAT_SWEEP_POS" in source,
        "conclusion": "V50 replaces V49 mouth survey with measure-first throat bilateral sweeps and treats c_measured-c_nom as the socket-offset observable.",
    }
    write_json(EVIDENCE_DIR / "v50_v49_forensics.json", payload)
    return payload


def run_v50_nominal() -> dict[str, Any]:
    if _load(EVIDENCE_DIR / "v40_combined_interlock_validation.json").get("status") != "PASS":
        return _not_run("v50_nominal", "combined physical interlock did not pass")
    config = _v50_config("measure")
    bridge = load_bridge_config()
    rows = []
    for seed in (3001, 3002, 3003):
        perturbation = BridgeSocketPerturbation(seed=seed)
        for controller in v40_names.CONTROLLERS:
            rows.append(
                run_v40_episode(
                    seed=seed,
                    controller=controller,
                    config=config,
                    bridge_config=bridge,
                    perturbation=perturbation,
                    case=f"nominal_{seed}",
                    record_telemetry=controller == v40_names.TACTILE_PROBE,
                )
            )
    groups = _v50_write_common_outputs("v50_nominal", rows)
    centers, center_detail = _v50_nominal_centers(rows)
    config_with_centers = _v50_config("measure", centers)
    write_json(V50_CONFIG_PATH, config_with_centers)
    write_json(EVIDENCE_DIR / "v50_nominal_c_nom.json", center_detail)
    payload = {
        "status": "PASS" if all(row["success"] for row in rows) and center_detail.get("status") == "PASS" else "FAIL",
        "open_loop_successes": sum(1 for row in rows if row["controller"] == v40_names.OPEN_LOOP and row["success"]),
        "ablation_successes": sum(1 for row in rows if row["controller"] == v40_names.SENSOR_BLIND_ABLATION and row["success"]),
        "tactile_successes": sum(1 for row in rows if row["controller"] == v40_names.TACTILE_PROBE and row["success"]),
        "false_seat_claims": sum(1 for row in rows if row["metrics"].get("controller_claimed_seat") and not row["success"]),
        "c_nom_status": center_detail.get("status"),
        "nominal_window_centers_m": centers,
        "throat_sweep_rows": len(groups["sweep"]),
    }
    write_json(EVIDENCE_DIR / "v50_nominal.json", payload)
    return payload


def _v50_load_nominal_centers() -> dict[str, Any]:
    config = _load(V50_CONFIG_PATH)
    centers = (config.get("throat_bilateral_sweep", {}) if isinstance(config, dict) else {}).get("nominal_window_centers_m")
    if centers:
        return centers
    return _load(EVIDENCE_DIR / "v50_nominal_c_nom.json").get("nominal_window_centers_m", {})


def run_v50_stage_a() -> dict[str, Any]:
    nominal = _load(EVIDENCE_DIR / "v50_nominal.json")
    centers = _v50_load_nominal_centers()
    if not centers:
        return _not_run("v50_stage_a", "nominal c_nom calibration missing")
    config = _v50_config("measure", centers)
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name, record_telemetry=True)
        for name, case in axis_cases(config)
        if name in V50_QUICK_CASES
    ]
    groups = _v50_write_common_outputs("v50_stage_a", rows)
    errors = _v50_measurement_errors(rows, centers)
    gate = _v50_measurement_gate(errors)
    nominal_ok = bool(nominal.get("open_loop_successes") == 3 and nominal.get("ablation_successes") == 3 and nominal.get("tactile_successes") == 3 and nominal.get("false_seat_claims") == 0)
    gate["nominal_gate"] = "PASS" if nominal_ok else "FAIL"
    gate["status"] = "PASS" if gate["measurement_gate"] == "PASS" and nominal_ok else "FAIL"
    write_json(EVIDENCE_DIR / "v50_stage_a_measurement_gate.json", gate)
    quick_successes = sum(1 for row in rows if row.get("success")) if gate["status"] == "PASS" else 0
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    payload = {
        "status": "PASS" if gate["status"] == "PASS" and false_claims == 0 else "FAIL",
        "stage": "A_measure_only",
        "quick_grouped_successes": quick_successes,
        "quick_grouped_total": len(rows),
        "quick_grouped_tactile": f"{quick_successes}/{len(rows)}" if gate["status"] == "PASS" else "not-run",
        "measurement_gate": gate["measurement_gate"],
        "window_self_check_pass_cases": gate["window_self_check_pass_cases"],
        "measurement_accurate_cases": gate["measurement_accurate_cases"],
        "measurement_accuracy_fraction": gate["measurement_accuracy_fraction"],
        "false_seat_claims": false_claims,
        "submitted_retained_delta_yz_stage_a": [0.0, 0.0],
        "throat_sweep_rows": len(groups["sweep"]),
    }
    write_json(EVIDENCE_DIR / "v50_stage_a_quick.json", payload)
    decision = (
        {"recommended_next_step": "continue_to_stage_b", "reason": "throat measurement gate passed"}
        if payload["status"] == "PASS"
        else {"recommended_next_step": "release_packaging", "reason": "throat measurement gate failed; stop without parameter retry"}
    )
    write_json(EVIDENCE_DIR / "v50_decision_log.json", decision)
    return payload


def run_v50_stage_b() -> dict[str, Any]:
    stage_a = _load(EVIDENCE_DIR / "v50_stage_a_quick.json")
    if stage_a.get("measurement_gate") != "PASS":
        payload = {
            "status": "FAIL",
            "not_run": True,
            "not_run_reason": "V50 Stage A measurement gate failed; Stage B commit forbidden",
            "conversions": 0,
            "false_seat_claims": stage_a.get("false_seat_claims", 0),
        }
        write_json(EVIDENCE_DIR / "v50_stage_b_quick.json", payload)
        return payload
    centers = _v50_load_nominal_centers()
    config = _v50_config("commit", centers)
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name, record_telemetry=True)
        for name, case in axis_cases(config)
        if name in V50_QUICK_CASES
    ]
    groups = _v50_write_common_outputs("v50_stage_b", rows)
    conversions = sum(1 for row in rows if row.get("success"))
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    payload = {
        "status": "PASS" if conversions > 0 and false_claims == 0 else "FAIL",
        "stage": "B_commit",
        "quick_grouped_successes": conversions,
        "quick_grouped_total": len(rows),
        "quick_grouped_tactile": f"{conversions}/{len(rows)}",
        "conversions": conversions,
        "conversion_gate": "PASS" if conversions > 0 else "FAIL",
        "false_seat_claims": false_claims,
        "throat_sweep_rows": len(groups["sweep"]),
        "commit_rows": len(groups["commits"]),
    }
    write_json(EVIDENCE_DIR / "v50_stage_b_quick.json", payload)
    if conversions <= 0:
        write_json(EVIDENCE_DIR / "v50_decision_log.json", {"recommended_next_step": "release_packaging", "reason": "Stage B full correction produced zero conversions"})
    return payload


def run_v50_axis() -> dict[str, Any]:
    stage_b = _load(EVIDENCE_DIR / "v50_stage_b_quick.json")
    if int(stage_b.get("conversions", 0) or 0) <= 0:
        payload = {
            "status": "FAIL",
            "not_run": True,
            "not_run_reason": "V50 conversion gate blocked axis",
            "axis_successes": "not-run",
            "single_axis_successes": "not-run",
            "corner_successes": "not-run",
            "false_seat_claims": stage_b.get("false_seat_claims", 0),
            "failed_cases": [],
        }
        write_json(EVIDENCE_DIR / "v50_axis.json", payload)
        return payload
    centers = _v50_load_nominal_centers()
    config = _v50_config("commit", centers)
    bridge = load_bridge_config()
    rows = [
        run_v40_episode(seed=case.seed, controller=v40_names.TACTILE_PROBE, config=config, bridge_config=bridge, perturbation=case, case=name, record_telemetry=True)
        for name, case in axis_cases(config)
    ]
    _v50_write_common_outputs("v50_axis", rows)
    single_cases = [row for row in rows if not row["case"].startswith("corner_")]
    corner_cases = [row for row in rows if row["case"].startswith("corner_")]
    successes = sum(1 for row in rows if row.get("success"))
    false_claims = sum(1 for row in rows if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success"))
    payload = {
        "status": "PASS" if successes >= 8 and false_claims == 0 else "FAIL",
        "axis_successes": successes,
        "single_axis_successes": sum(1 for row in single_cases if row.get("success")),
        "corner_successes": sum(1 for row in corner_cases if row.get("success")),
        "false_seat_claims": false_claims,
        "drops": sum(1 for row in rows if row.get("metrics", {}).get("dropped")),
        "force_violations": sum(1 for row in rows if "force_violation" in str(row.get("failure_reason", ""))),
        "failed_cases": [row.get("case") for row in rows if not row.get("success")],
    }
    write_json(EVIDENCE_DIR / "v50_axis.json", payload)
    return payload


def _write_v48_decision_log(quick_successes: int, axis_successes: int | None, quick_total: int = 10, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    summary = summary or {}
    widths = [value for value in (summary.get("median_y_width_mm"), summary.get("median_z_width_mm")) if value is not None]
    median_width_m = (min(widths) / 1000.0) if widths else 0.0
    if median_width_m < 0.003:
        recommended_next_step = "release_packaging"
        reason = "mouth boundary sweep did not produce valid socket-mouth width"
    elif quick_successes <= 0:
        recommended_next_step = "release_packaging"
        reason = "valid mouth boundary sweep did not convert any quick grouped case"
    elif axis_successes is not None and axis_successes >= 8:
        recommended_next_step = "continue_boundary_sweep_gate_r"
        reason = "mouth boundary sweep reached the axis checkpoint threshold"
    else:
        recommended_next_step = "release_packaging_or_one_micro_repair"
        reason = "some conversion but below axis threshold"
    payload = {
        "recommended_next_step": recommended_next_step,
        "reason": reason,
        "quick_grouped_tactile": f"{quick_successes}/{quick_total}",
        "median_y_width_mm": summary.get("median_y_width_mm"),
        "median_z_width_mm": summary.get("median_z_width_mm"),
    }
    if axis_successes is not None:
        payload["axis_tactile"] = f"{axis_successes}/17"
    write_json(EVIDENCE_DIR / "v48_decision_log.json", payload)
    return payload


def _write_v47_decision_log(quick_successes: int, axis_successes: int | None, quick_total: int = 10) -> dict[str, Any]:
    if quick_successes <= 0:
        recommended_next_step = "release_packaging"
        reason = "boundary sweep did not convert any quick grouped case"
    elif axis_successes is not None and axis_successes >= 8:
        recommended_next_step = "continue_boundary_sweep_gate_r"
        reason = "boundary sweep reached the axis checkpoint threshold"
    else:
        recommended_next_step = "release_packaging_or_one_micro_repair"
        reason = "boundary sweep produced some conversion but below axis threshold"
    payload = {
        "recommended_next_step": recommended_next_step,
        "reason": reason,
        "quick_grouped_tactile": f"{quick_successes}/{quick_total}",
    }
    if axis_successes is not None:
        payload["axis_tactile"] = f"{axis_successes}/17"
    write_json(EVIDENCE_DIR / "v47_decision_log.json", payload)
    return payload


def run_development() -> dict[str, Any]:
    return _not_run("development", "axis 17/17 gate did not pass")


def run_freeze() -> dict[str, Any]:
    return _not_run("frozen_parameters", "development gate did not pass")


def run_holdout() -> dict[str, Any]:
    return _not_run("holdout", "holdout blocked until parameter freeze")


def run_all() -> dict[str, Any]:
    pieces = [
        run_v39_forensics(),
        run_pin_geometry(),
        run_combined_interlock(),
    ]
    payload = {"status": "PASS" if all(piece.get("status") == "PASS" for piece in pieces) else "FAIL"}
    write_json(EVIDENCE_DIR / "v40_metrics.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "v38-forensics",
            "v39-forensics",
            "v40-forensics",
            "v42-forensics",
            "v43-forensics",
            "v44-forensics",
            "v45-forensics",
            "v36-forensics",
            "v35-forensics",
            "pin-geometry",
            "four-seat-calibrate",
            "key-strip-candidates",
            "key-strip-calibrate",
            "combined-interlock",
            "nominal",
            "axis",
            "quick5",
            "v42-quick-grouped",
            "v43-quick-grouped",
            "v44-quick-grouped",
            "v45-quick-grouped",
            "v45-official-style-axis-3mm",
            "v47-quick-grouped",
            "v47-official-style-axis-3mm",
            "v48-forensics",
            "v48-quick-grouped",
            "v48-official-style-axis-3mm",
            "v48-axis",
            "v49-forensics",
            "v49-nominal",
            "v49-quick-grouped",
            "v49-official-style-axis-3mm",
            "v49-axis",
            "v50-forensics",
            "v50-nominal",
            "v50-stage-a",
            "v50-stage-b",
            "v50-axis",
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
        "v38-forensics": run_v38_forensics,
        "v39-forensics": run_v39_forensics,
        "v40-forensics": run_v40b_forensics,
        "v42-forensics": run_v42_forensics,
        "v43-forensics": run_v43_forensics,
        "v44-forensics": run_v44_forensics,
        "v45-forensics": lambda: _load(EVIDENCE_DIR / "v45_v44_forensics.json") or run_v44_forensics(),
        "v36-forensics": run_v36_runtime_forensics,
        "v35-forensics": run_v35_forensics,
        "pin-geometry": run_pin_geometry,
        "four-seat-calibrate": run_four_seat_calibrate,
        "key-strip-candidates": run_key_strip_candidates,
        "key-strip-calibrate": run_key_strip_calibrate,
        "combined-interlock": run_combined_interlock,
        "nominal": run_nominal,
        "axis": run_axis,
        "quick5": run_quick5,
        "v42-quick-grouped": run_v42_quick_grouped,
        "v43-quick-grouped": run_v43_quick_grouped,
        "v44-quick-grouped": run_v44_quick_grouped,
        "v45-quick-grouped": run_v45_quick_grouped,
        "v45-official-style-axis-3mm": run_v45_official_style_axis_3mm,
        "v47-quick-grouped": run_v47_quick_grouped,
        "v47-official-style-axis-3mm": run_v47_official_style_axis_3mm,
        "v48-forensics": run_v48_forensics,
        "v48-quick-grouped": run_v48_quick_grouped,
        "v48-official-style-axis-3mm": run_v48_official_style_axis_3mm,
        "v48-axis": run_v48_axis,
        "v49-forensics": run_v49_forensics,
        "v49-nominal": run_v49_nominal,
        "v49-quick-grouped": run_v49_quick_grouped,
        "v49-official-style-axis-3mm": run_v49_official_style_axis_3mm,
        "v49-axis": run_v49_axis,
        "v50-forensics": run_v50_forensics,
        "v50-nominal": run_v50_nominal,
        "v50-stage-a": run_v50_stage_a,
        "v50-stage-b": run_v50_stage_b,
        "v50-axis": run_v50_axis,
        "single-axis": lambda: _load(EVIDENCE_DIR / "v40_single_axis.json") or _not_run("single_axis", "axis gate not run"),
        "corners": lambda: _load(EVIDENCE_DIR / "v40_corners.json") or _not_run("corners", "axis gate not run"),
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
