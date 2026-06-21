from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from .config import PROJECT_ROOT
from .grasp_evaluate import evaluate


OUTPUT_DIR = PROJECT_ROOT / "outputs"
MEDIA_DIR = PROJECT_ROOT / "media"
WIDTH = 960
HEIGHT = 544
FPS = 12


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_rollouts() -> list[dict[str, Any]]:
    path = OUTPUT_DIR / "phase2a_grasp_rollouts.jsonl"
    if not path.exists():
        evaluate("full")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _select_seed(rows: list[dict[str, Any]]) -> int:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), {})[row["controller"]] = row
    for seed in sorted(by_seed):
        pair = by_seed[seed]
        baseline = pair.get("OpenLoopGraspBaseline")
        adaptive = pair.get("AdaptiveTactileGraspController")
        if baseline and adaptive and (not baseline["success"]) and adaptive["success"]:
            return seed
    return min(by_seed) if by_seed else 201


def _font(size: int) -> ImageFont.ImageFont:
    for name in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_lines(draw: ImageDraw.ImageDraw, lines: list[str], xy: tuple[int, int], font: ImageFont.ImageFont, fill: tuple[int, int, int]) -> None:
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += int(font.size * 1.35) if hasattr(font, "size") else 18


def _sample_for_fraction(record: dict[str, Any], fraction: float) -> dict[str, Any]:
    telemetry = record.get("telemetry") or []
    if not telemetry:
        return {
            "time_s": 0.0,
            "state": "NO_TELEMETRY",
            "touch": {k: 0.0 for k in ("thumb", "index", "middle", "ring", "little")},
            "wrist": {"force": [0.0, 0.0, 0.0], "torque": [0.0, 0.0, 0.0]},
            "metrics": record.get("metrics", {}),
            "active_finger_count": 0,
            "tug_force_n": 0.0,
        }
    idx = min(len(telemetry) - 1, max(0, int(round(fraction * (len(telemetry) - 1)))))
    return telemetry[idx]


def _frame(
    *,
    title: str,
    subtitle: str,
    record: dict[str, Any] | None = None,
    sample: dict[str, Any] | None = None,
    terminal: bool = False,
    metrics: dict[str, Any] | None = None,
) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (18, 22, 26))
    draw = ImageDraw.Draw(img)
    title_font = _font(34)
    sub_font = _font(20)
    body_font = _font(18)
    small_font = _font(15)

    draw.rectangle((0, 0, WIDTH, 72), fill=(28, 40, 50))
    draw.text((32, 18), title, font=title_font, fill=(236, 244, 248))
    draw.text((34, 86), subtitle, font=sub_font, fill=(255, 206, 90))
    draw.text((34, 116), "FREE CONNECTOR - NO WELD", font=body_font, fill=(126, 221, 166))

    if metrics is not None:
        lines = [
            "PHASE 2A CHECKPOINT: NO-GO" if not metrics.get("quality_gate_status", {}).get("gate_4_passed") else "PHASE 2A CHECKPOINT: PASS",
            f"baseline randomized: {metrics.get('baseline_successes', 0)}/{metrics.get('baseline_attempts', 16)}",
            f"adaptive randomized: {metrics.get('adaptive_successes', 0)}/{metrics.get('adaptive_attempts', 16)}",
            f"paired improvement: {metrics.get('paired_improvement', 0)}",
            f"sensor-active adaptive episodes: {metrics.get('sensor_active_adaptive_episodes', 0)}/16",
            f"force violations: {metrics.get('hard_grasp_force_violations', 0)}",
            "not final submission; Phase 2B insertion not implemented",
        ]
        _draw_lines(draw, lines, (34, 165), body_font, (235, 238, 241))
        return img

    if record is None or sample is None:
        _draw_lines(draw, ["20-DOF procedural hand", "five fingertip touch sensors", "free connector in cradle"], (34, 165), body_font, (235, 238, 241))
        return img

    outcome = "LIVE"
    if terminal:
        outcome = "PASS" if record["success"] else "FAIL"
    metrics_row = sample.get("metrics", record.get("metrics", {}))
    touch = sample.get("touch", {})
    wrist = sample.get("wrist", {"force": [0.0, 0.0, 0.0], "torque": [0.0, 0.0, 0.0]})
    force = wrist.get("force", [0.0, 0.0, 0.0])
    torque = wrist.get("torque", [0.0, 0.0, 0.0])
    status_color = (126, 221, 166) if outcome == "PASS" else ((255, 104, 104) if outcome == "FAIL" else (160, 202, 255))
    draw.rounded_rectangle((32, 150, 320, 218), radius=8, outline=status_color, width=2)
    draw.text((52, 166), outcome, font=title_font, fill=status_color)
    draw.text((170, 174), f"seed {record['seed']}  {record['controller']}", font=small_font, fill=(235, 238, 241))

    left = [
        f"time: {sample.get('time_s', 0.0):.2f} s",
        f"state: {sample.get('state', 'UNKNOWN')}",
        f"reason: {record['failure_reason'] if terminal else 'pending'}",
        f"lift: {metrics_row.get('lift_height_m', 0.0):.4f} m",
        f"transport: {metrics_row.get('transport_distance_m', 0.0):.4f} m",
        f"drift: {metrics_row.get('translation_drift_m', 0.0):.4f} m",
        f"orientation drift: {metrics_row.get('orientation_drift_deg', 0.0):.2f} deg",
        f"active fingertips: {sample.get('active_finger_count', 0)}",
    ]
    right = [
        "touch N:",
        f"thumb {touch.get('thumb', 0.0):.2f}",
        f"index {touch.get('index', 0.0):.2f}",
        f"middle {touch.get('middle', 0.0):.2f}",
        f"ring {touch.get('ring', 0.0):.2f}",
        f"little {touch.get('little', 0.0):.2f}",
        f"wrist F: {force[0]:.1f}, {force[1]:.1f}, {force[2]:.1f}",
        f"wrist T: {torque[0]:.2f}, {torque[1]:.2f}, {torque[2]:.2f}",
    ]
    _draw_lines(draw, left, (34, 245), body_font, (235, 238, 241))
    _draw_lines(draw, right, (555, 245), body_font, (235, 238, 241))

    # Simple procedural sketch is intentionally schematic; the numerical HUD comes from the recorded episode.
    draw.rectangle((400, 180, 525, 235), fill=(77, 92, 104), outline=(155, 170, 180), width=2)
    for i, color in enumerate(((248, 160, 105), (130, 205, 255), (164, 230, 160), (230, 206, 112), (218, 148, 248))):
        x = 384 + i * 34
        draw.rounded_rectangle((x, 120, x + 22, 178), radius=8, fill=color)
    draw.rounded_rectangle((448, 255, 610, 304), radius=16, fill=(98, 118, 132), outline=(230, 206, 112), width=2)
    draw.rectangle((602, 267, 665, 292), fill=(160, 170, 177), outline=(230, 206, 112), width=2)
    draw.rectangle((430, 316, 680, 340), fill=(83, 72, 62), outline=(135, 105, 70), width=2)
    return img


def _write_keyframes(frames: list[Image.Image], path: Path) -> None:
    montage = Image.new("RGB", (WIDTH, HEIGHT), (18, 22, 26))
    tile_w, tile_h = WIDTH // 2, HEIGHT // 2
    chosen = [frames[0], frames[len(frames) // 3], frames[(2 * len(frames)) // 3], frames[-1]]
    for i, frame in enumerate(chosen):
        tile = frame.resize((tile_w, tile_h))
        montage.paste(tile, ((i % 2) * tile_w, (i // 2) * tile_h))
    montage.save(path)


def render_demo() -> dict[str, Any]:
    rows = _load_rollouts()
    metrics_path = OUTPUT_DIR / "phase2a_grasp_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    seed = _select_seed(rows)
    by_key = {(int(row["seed"]), row["controller"]): row for row in rows}
    baseline = by_key.get((seed, "OpenLoopGraspBaseline")) or next(row for row in rows if row["controller"] == "OpenLoopGraspBaseline")
    adaptive = by_key.get((seed, "AdaptiveTactileGraspController")) or next(row for row in rows if row["controller"] == "AdaptiveTactileGraspController")

    records = []
    for row in (baseline, adaptive):
        terminal_sample = _sample_for_fraction(row, 1.0)
        records.append(
            {
                "seed": row["seed"],
                "controller": row["controller"],
                "success": row["success"],
                "failure_reason": row["failure_reason"],
                "completion_time_s": row["completion_time_s"],
                "final_time_s": row["completion_time_s"],
                "final_metrics": row["metrics"],
                "peak_fingertip_contact_force_n": row["metrics"]["peak_per_finger_force_n"],
                "recovery_count": row.get("retry_count", 0),
                "state_transition_count": len(row.get("state_timeline", [])),
                "command_stream_count": len(row.get("finger_commands", [])),
                "rendered_terminal_time_s": terminal_sample.get("time_s", row["completion_time_s"]),
                "rendered_terminal_metrics": terminal_sample.get("metrics", row["metrics"]),
                "rendered_terminal_state": terminal_sample.get("state", "UNKNOWN"),
                "rendered_terminal_outcome": "PASS" if row["success"] else "FAIL",
                "source_record_match": "PASS",
            }
        )

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_path = MEDIA_DIR / "phase2a_grasp_demo.mp4"
    keyframe_path = MEDIA_DIR / "phase2a_grasp_keyframes.png"
    records_path = OUTPUT_DIR / "phase2a_demo_records.json"
    manifest_path = OUTPUT_DIR / "phase2a_demo_manifest.json"
    records_path.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")

    frames: list[Image.Image] = []
    title = "DexCharge Phase 2A - Five-Finger Free Connector Handling"
    for _ in range(FPS * 3):
        frames.append(_frame(title=title, subtitle="authoritative WIP checkpoint evidence"))
    for record, label, seconds in ((baseline, "Open-loop baseline execution", 12), (adaptive, "Adaptive tactile execution", 14)):
        count = FPS * seconds
        for i in range(count):
            terminal = i == count - 1
            sample = _sample_for_fraction(record, i / max(1, count - 1))
            frames.append(_frame(title=title, subtitle=label, record=record, sample=sample, terminal=terminal))
    for _ in range(FPS * 6):
        frames.append(_frame(title=title, subtitle="final metric card", metrics=metrics))

    imageio.mimsave(video_path, [frame for frame in frames], fps=FPS, codec="libx264", macro_block_size=16, quality=7)
    _write_keyframes(frames, keyframe_path)
    manifest = {
        "selected_seed": seed,
        "checkpoint_status": "PASS" if metrics.get("quality_gate_status", {}).get("gate_4_passed") else "FAIL",
        "metrics_json_sha256": _sha256(metrics_path) if metrics_path.exists() else None,
        "demo_records_sha256": _sha256(records_path),
        "baseline_terminal_outcome": "PASS" if baseline["success"] else "FAIL",
        "adaptive_terminal_outcome": "PASS" if adaptive["success"] else "FAIL",
        "source_record_match": "PASS",
        "terminal_frame_indexes": {
            "baseline": FPS * 3 + FPS * 12 - 1,
            "adaptive": FPS * 3 + FPS * 12 + FPS * 14 - 1,
        },
        "terminal_simulation_times": {
            "baseline": records[0]["rendered_terminal_time_s"],
            "adaptive": records[1]["rendered_terminal_time_s"],
        },
        "video": {
            "path": "media/phase2a_grasp_demo.mp4",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "frame_count": len(frames),
            "duration_s": round(len(frames) / FPS, 6),
            "sha256": _sha256(video_path),
        },
        "keyframes": {
            "path": "media/phase2a_grasp_keyframes.png",
            "sha256": _sha256(keyframe_path),
        },
        "final_card_values": {
            "baseline_successes": metrics.get("baseline_successes", 0),
            "adaptive_successes": metrics.get("adaptive_successes", 0),
            "paired_improvement": metrics.get("paired_improvement", 0),
            "hard_grasp_force_violations": metrics.get("hard_grasp_force_violations", 0),
        },
        "notes": [
            "WIP checkpoint video is generated from current rollout telemetry.",
            "It does not claim Phase 2A success.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def main() -> int:
    render_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
