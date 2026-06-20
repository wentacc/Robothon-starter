from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import PROJECT_ROOT, load_config
from .episode import CONTROLLER_TYPES, initialize_episode_state, make_observation, run_episode
from .evaluate import evaluate
from .scene import load_model, new_data, perturbation_from_seed
from .sensors import contact_summary, finite_state, insertion_metrics, touch_vector, compliance_positions


WIDTH = 960
HEIGHT = 544
FPS = 12
PREFERRED_DEMO_SEED = 105


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _draw_text_box(img: Image.Image, lines: list[str], xy: tuple[int, int], size: int = 20) -> None:
    draw = ImageDraw.Draw(img)
    font = _font(size)
    x, y = xy
    line_h = size + 7
    width = max(draw.textlength(line, font=font) for line in lines) if lines else 1
    draw.rectangle([x - 10, y - 8, x + int(width) + 14, y + line_h * len(lines) + 4], fill=(0, 0, 0, 155))
    for i, line in enumerate(lines):
        draw.text((x, y + i * line_h), line, fill=(255, 255, 255), font=font)


def _title_frame(text: str, subtitle: str) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (18, 21, 24))
    draw = ImageDraw.Draw(img)
    title_font = _font(42)
    sub_font = _font(24)
    label_font = _font(20)
    draw.text((64, 170), text, fill=(245, 245, 245), font=title_font)
    draw.text((66, 230), subtitle, fill=(215, 220, 225), font=sub_font)
    draw.text((66, 300), "PHASE 1 DEVELOPMENT FIXTURE - DEXTEROUS HAND INTEGRATION NEXT", fill=(255, 210, 80), font=label_font)
    return np.asarray(img)


def _metrics_lines(controller_name: str, seed: int, state: str, data: dict[str, Any], outcome: dict[str, Any]) -> list[str]:
    touch = data["touch"]
    comp = data["compliance"]
    status = "PASS" if outcome["success"] else "FAIL"
    return [
        f"seed={seed}  controller={controller_name}",
        f"state={state}  final={status}  reason={outcome['failure_reason']}",
        f"depth={data['insertion_depth_m']:.4f} m  peakF={data['peak_contact_force_n']:.2f} N",
        f"touch L/R/T/B={touch['left']:.2f}/{touch['right']:.2f}/{touch['top']:.2f}/{touch['bottom']:.2f} N",
        f"compliance y/z={comp['y']:.4f}/{comp['z']:.4f} m  recoveries={data['recovery_count']}",
    ]


def render_segment(seed: int, controller_key: str, outcome: dict[str, Any], max_time_s: float = 5.0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    cfg = load_config()
    perturbation = perturbation_from_seed(seed, cfg.perturbation)
    model = load_model(perturbation)
    data = new_data(model)
    initialize_episode_state(model, data)
    controller_cls = CONTROLLER_TYPES[controller_key]
    controller = controller_cls(cfg.controller)
    controller.reset()
    renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
    frames: list[np.ndarray] = []
    keyframes: list[np.ndarray] = []
    dt = cfg.simulation.timestep_s
    steps_per_control = max(1, int(round(cfg.simulation.control_dt_s / dt)))
    steps_per_frame = max(1, int(round(1.0 / FPS / dt)))
    total_steps = int(round(max_time_s / dt))
    last_state = ""
    recovery_count = 0
    peak_force = 0.0

    for step in range(total_steps):
        now = float(data.time)
        if step % steps_per_control == 0:
            obs = make_observation(model, data, now, finite_state(data))
            cmd = controller.step(obs)
            data.ctrl[:] = cmd.ctrl
            last_state = cmd.state.value
            recovery_count = controller.recovery_count
        mujoco.mj_step(model, data)
        if step % steps_per_frame == 0:
            metrics = insertion_metrics(model, data)
            contacts = contact_summary(model, data)
            peak_force = max(peak_force, contacts.peak_force_n)
            touches = touch_vector(model, data)
            compliance = compliance_positions(model, data)
            renderer.update_scene(data, camera="overview_cam")
            img = Image.fromarray(renderer.render())
            telemetry = {
                "touch": touches,
                "compliance": compliance,
                "insertion_depth_m": metrics["insertion_depth_m"],
                "peak_contact_force_n": peak_force,
                "recovery_count": recovery_count,
            }
            _draw_text_box(img, _metrics_lines(controller_cls.name, seed, last_state, telemetry, outcome), (28, 28), size=19)
            _draw_text_box(img, ["PHASE 1 DEVELOPMENT FIXTURE", "DEXTEROUS HAND INTEGRATION NEXT"], (28, 430), size=20)
            arr = np.asarray(img)
            frames.extend([arr, arr])  # 0.5x slow motion, still generated from live frames.
            if len(keyframes) < 4 and step > total_steps * (len(keyframes) + 1) / 5:
                keyframes.append(arr)
    return frames, keyframes


def _select_demo_seed(metrics: dict[str, Any]) -> int:
    paired = metrics.get("paired_rows", [])
    candidates = [
        int(row["seed"])
        for row in paired
        if not bool(row["baseline_success"]) and bool(row["tactile_success"])
    ]
    if PREFERRED_DEMO_SEED in candidates:
        return PREFERRED_DEMO_SEED
    if not candidates:
        raise RuntimeError("no paired seed has baseline failure and tactile success")
    return candidates[0]


def _final_card(metrics: dict[str, Any]) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (245, 246, 248))
    draw = ImageDraw.Draw(img)
    title = _font(34)
    body = _font(24)
    small = _font(20)
    draw.text((58, 62), "DexCharge Phase 1 Paired Evidence", fill=(15, 18, 20), font=title)
    lines = [
        f"Baseline: {metrics['baseline_successes']}/{metrics['baseline_attempts']} successes",
        f"Blind tactile: {metrics['tactile_successes']}/{metrics['tactile_attempts']} successes",
        f"Paired improvement: {metrics['paired_improvement']}",
        f"Sensor-active tactile episodes: {metrics['sensor_active_episodes']}",
        f"Validation is intentionally gate-based; failing seeds remain visible.",
    ]
    for i, line in enumerate(lines):
        draw.text((62, 135 + i * 42), line, fill=(25, 30, 35), font=body)
    draw.text((62, 410), "PHASE 1 ENGINEERING EVIDENCE - NOT FINAL SUBMISSION", fill=(170, 65, 20), font=small)
    return np.asarray(img)


def _keyframe_montage(keyframes: list[np.ndarray], metrics: dict[str, Any], path: Path, baseline: dict[str, Any], tactile: dict[str, Any]) -> None:
    labels = [
        f"baseline {('PASS' if baseline['success'] else 'FAIL')}: {baseline['failure_reason']}",
        "tactile search / contact",
        "tactile alignment",
        f"tactile {('PASS' if tactile['success'] else 'FAIL')}: {tactile['failure_reason']}",
        "paired metrics card",
    ]
    card = _final_card(metrics)
    frames = (keyframes + [card])[:5]
    thumbs = []
    for frame, label in zip(frames, labels):
        img = Image.fromarray(frame).resize((384, 218))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 384, 28], fill=(0, 0, 0))
        draw.text((8, 6), label, fill=(255, 255, 255), font=_font(16))
        thumbs.append(img)
    canvas = Image.new("RGB", (768, 654), (235, 238, 240))
    positions = [(0, 0), (384, 0), (0, 218), (384, 218), (192, 436)]
    for img, pos in zip(thumbs, positions):
        canvas.paste(img, pos)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def render_demo() -> dict[str, Any]:
    media = PROJECT_ROOT / "media"
    media.mkdir(parents=True, exist_ok=True)
    metrics_path = PROJECT_ROOT / "outputs" / "phase1_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = evaluate("full")

    seed = _select_demo_seed(metrics)
    cfg = load_config()
    baseline_record = run_episode(seed=seed, controller_name="baseline", config=cfg, record_telemetry=False)
    tactile_record = run_episode(seed=seed, controller_name="tactile", config=cfg, record_telemetry=False)
    if baseline_record["success"] or not tactile_record["success"]:
        raise RuntimeError(f"demo seed {seed} is not baseline-fail/tactile-pass in fresh rerun")

    video_path = media / "phase1_demo.mp4"
    keyframe_path = media / "phase1_keyframes.png"
    all_frames: list[np.ndarray] = []
    all_frames.extend([_title_frame("DexCharge Phase 1", "Blind Tactile Connector Mating")] * (FPS * 3))
    baseline_frames, baseline_keys = render_segment(seed, "baseline", baseline_record)
    tactile_frames, tactile_keys = render_segment(seed, "tactile", tactile_record)
    all_frames.extend(baseline_frames)
    all_frames.extend(tactile_frames)
    all_frames.extend([_final_card(metrics)] * (FPS * 4))
    with imageio.get_writer(video_path, fps=FPS, codec="libx264", quality=7, macro_block_size=16) as writer:
        for frame in all_frames:
            writer.append_data(frame)
    _keyframe_montage([baseline_keys[-1], *tactile_keys[:3]], metrics, keyframe_path, baseline_record, tactile_record)
    manifest_path = PROJECT_ROOT / "outputs" / "phase1_demo_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "selected_seed": seed,
        "true_perturbation": baseline_record["true_perturbation"],
        "baseline_success": baseline_record["success"],
        "baseline_reason": baseline_record["failure_reason"],
        "tactile_success": tactile_record["success"],
        "tactile_reason": tactile_record["failure_reason"],
        "metrics_json_sha256": _sha256(metrics_path),
        "frame_count": len(all_frames),
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "duration_s": round(len(all_frames) / FPS, 3),
        "video_sha256": _sha256(video_path),
        "keyframes_sha256": _sha256(keyframe_path),
        "final_card_values": {
            "baseline_successes": metrics["baseline_successes"],
            "baseline_attempts": metrics["baseline_attempts"],
            "tactile_successes": metrics["tactile_successes"],
            "tactile_attempts": metrics["tactile_attempts"],
            "paired_improvement": metrics["paired_improvement"],
            "sensor_active_episodes": metrics["sensor_active_episodes"],
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "video": str(video_path.relative_to(PROJECT_ROOT)),
        "keyframes": str(keyframe_path.relative_to(PROJECT_ROOT)),
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "selected_seed": seed,
        "frames": len(all_frames),
        "fps": FPS,
        "duration_s": round(len(all_frames) / FPS, 3),
        "width": WIDTH,
        "height": HEIGHT,
        "size_bytes": video_path.stat().st_size,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    render_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
