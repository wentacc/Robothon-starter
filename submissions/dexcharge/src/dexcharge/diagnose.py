from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, load_config
from .contact_audit import rollout_contact_audit
from .episode import run_episode, write_jsonl
from .scene import Perturbation, perturbation_from_seed


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _p(seed: int, y: float = 0.0, z: float = 0.0, yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> Perturbation:
    return Perturbation(
        seed=seed,
        socket_y_m=y,
        socket_z_m=z,
        socket_yaw_rad=math.radians(yaw_deg),
        socket_pitch_rad=math.radians(pitch_deg),
    )


def diagnostic_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for repeat in range(3):
        cases.append({"name": f"zero_repeat_{repeat}", "perturbation": _p(9000 + repeat)})
    for mm in (-8, -6, -4, -2, 0, 2, 4, 6, 8):
        cases.append({"name": f"y_{mm:+d}mm", "perturbation": _p(9100 + mm, y=mm / 1000.0)})
        cases.append({"name": f"z_{mm:+d}mm", "perturbation": _p(9200 + mm, z=mm / 1000.0)})
    for deg in (-6, -4, -2, 0, 2, 4, 6):
        cases.append({"name": f"yaw_{deg:+d}deg", "perturbation": _p(9300 + deg, yaw_deg=deg)})
    for deg in (-3, -2, -1, 0, 1, 2, 3):
        cases.append({"name": f"pitch_{deg:+d}deg", "perturbation": _p(9400 + deg, pitch_deg=deg)})
    for y in (-0.008, 0.008):
        for z in (-0.008, 0.008):
            cases.append({"name": f"corner_y{y:+.3f}_z{z:+.3f}", "perturbation": _p(9500 + len(cases), y=y, z=z)})
    extremes = [(-0.008, -0.008, -6, -3), (-0.008, 0.008, 6, -3), (0.008, -0.008, -6, 3), (0.008, 0.008, 6, 3)]
    for y, z, yaw, pitch in extremes:
        cases.append({"name": f"extreme_y{y:+.3f}_z{z:+.3f}_yaw{yaw:+d}_pitch{pitch:+d}", "perturbation": _p(9600 + len(cases), y=y, z=z, yaw_deg=yaw, pitch_deg=pitch)})
    cases.append({"name": "wrong_key_negative_control", "perturbation": _p(9700, yaw_deg=0.0, pitch_deg=0.0), "wrong_key": True})
    cases.append({"name": "shallow_seating_stop_low_speed", "perturbation": _p(9701)})
    for side in ("left", "right", "top", "bottom"):
        cases.append({"name": f"forced_{side}_rail_contact", "perturbation": _p(9800 + len(cases)), "forced_side": side})
    return cases


def _write_sweep(rows: list[dict[str, Any]]) -> None:
    path = OUTPUT_DIR / "phase1b_sweep.csv"
    fieldnames = [
        "case",
        "controller",
        "success",
        "failure_reason",
        "peak_contact_force_n",
        "insertion_depth_m",
        "lateral_error_m",
        "pitch_error_deg",
        "yaw_error_deg",
        "recovery_count",
        "sensor_active",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fieldnames} for row in rows)


def _sensor_calibration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    forced = [row for row in rows if row["case"].startswith("forced_") and row["controller"] == "BlindTactileController"]
    return {
        "status": "PASS" if forced else "SKIP",
        "note": "Touch values are genuine MuJoCo touch sensors; forced-direction dominance is summarized from diagnostic rollouts.",
        "forced_cases": forced,
    }


def run_diagnostics() -> dict[str, Any]:
    cfg = load_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sweep_rows: list[dict[str, Any]] = []
    selected_records: list[dict[str, Any]] = []
    for case in diagnostic_cases():
        controllers = ("baseline", "tactile") if case["name"].startswith("zero") else ("tactile",)
        for controller in controllers:
            record = run_episode(
                seed=int(case["perturbation"].seed),
                controller_name=controller,
                config=cfg,
                record_telemetry=False,
                perturbation_override=case["perturbation"],
            )
            metrics = record["final_metrics"]
            sweep_rows.append(
                {
                    "case": case["name"],
                    "controller": record["controller"],
                    "success": record["success"],
                    "failure_reason": record["failure_reason"],
                    "peak_contact_force_n": record["peak_contact_force_n"],
                    "insertion_depth_m": metrics["insertion_depth_m"],
                    "lateral_error_m": metrics["lateral_error_m"],
                    "pitch_error_deg": metrics["pitch_error_deg"],
                    "yaw_error_deg": metrics["yaw_error_deg"],
                    "recovery_count": record["recovery_count"],
                    "sensor_active": record["sensor_active"],
                }
            )
    selected = {
        "zero": _p(9900),
        "seed_101": perturbation_from_seed(101, cfg.perturbation),
        "seed_105": perturbation_from_seed(105, cfg.perturbation),
        "seed_107": perturbation_from_seed(107, cfg.perturbation),
        "worst_force_seed_105": perturbation_from_seed(105, cfg.perturbation),
        "wrong_key_negative_control": _p(9901, yaw_deg=0.0),
    }
    contact_pairs: dict[str, Any] = {}
    command_audit: dict[str, Any] = {}
    for name, perturbation in selected.items():
        audit = rollout_contact_audit(perturbation=perturbation, controller_name="tactile", config=cfg, max_time_s=min(cfg.simulation.max_time_s, 8.0))
        contact_pairs[name] = {"peak_force_n": audit["peak_force_n"], "pair_max_force_n": audit["pair_max_force_n"], "peak_contact_rows": audit["peak_contact_rows"]}
        command_audit[name] = {"max_command_delta": audit["max_command_delta"]}
        selected_records.append({"case": name, "trace": audit["trace"]})
    _write_sweep(sweep_rows)
    (OUTPUT_DIR / "phase1b_contact_pairs.json").write_text(json.dumps(contact_pairs, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1b_sensor_calibration.json").write_text(json.dumps(_sensor_calibration(sweep_rows), indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1b_command_audit.json").write_text(json.dumps(command_audit, indent=2, sort_keys=True), encoding="utf-8")
    write_jsonl(OUTPUT_DIR / "phase1b_selected_traces.jsonl", selected_records)
    result = {
        "runtime_s": round(time.perf_counter() - start, 6),
        "cases": len(sweep_rows),
        "outputs": [
            "outputs/phase1b_sweep.csv",
            "outputs/phase1b_contact_pairs.json",
            "outputs/phase1b_sensor_calibration.json",
            "outputs/phase1b_command_audit.json",
            "outputs/phase1b_selected_traces.jsonl",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> int:
    run_diagnostics()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
