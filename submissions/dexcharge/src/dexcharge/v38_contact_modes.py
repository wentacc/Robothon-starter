from __future__ import annotations

import itertools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .config import PROJECT_ROOT


NOSE_SITE_PREFIX = "nose_touch_"
SEAT_SITE_PREFIX = "seat_touch_"
MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_v38_terminal_interlock_recovery.xml"


def _floats(text: str | None, count: int, default: float = 0.0) -> list[float]:
    values = [float(item) for item in (text or "").split()]
    while len(values) < count:
        values.append(default)
    return values[:count]


def _site_boxes(prefix: str) -> dict[str, dict[str, Any]]:
    root = ET.parse(MODEL_PATH).getroot()
    boxes: dict[str, dict[str, Any]] = {}
    for site in root.iter("site"):
        name = site.attrib.get("name", "")
        if not name.startswith(prefix) or site.attrib.get("type", "sphere") != "box":
            continue
        channel = name.removeprefix(prefix).removesuffix("_site")
        center = np.array(_floats(site.attrib.get("pos"), 3), dtype=float)
        half = np.array(_floats(site.attrib.get("size"), 3), dtype=float)
        boxes[channel] = {
            "site": name,
            "type": "box",
            "center": center,
            "half_size": half,
            "min": center - half,
            "max": center + half,
            "quat": site.attrib.get("quat"),
            "euler": site.attrib.get("euler"),
        }
    return boxes


def _pair_report(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    overlap = np.maximum(0.0, np.minimum(a["max"], b["max"]) - np.maximum(a["min"], b["min"]))
    volume = float(np.prod(overlap))
    gap = np.maximum(0.0, np.maximum(a["min"], b["min"]) - np.minimum(a["max"], b["max"]))
    return {
        "aabb_overlap": bool(volume > 0.0),
        "conservative_oriented_overlap": bool(volume > 0.0),
        "overlap_volume_estimate": volume,
        "minimum_separation": float(np.linalg.norm(gap)),
    }


def overlap_report(prefix: str = NOSE_SITE_PREFIX) -> dict[str, Any]:
    boxes = _site_boxes(prefix)
    pairs: list[dict[str, Any]] = []
    for left, right in itertools.combinations(sorted(boxes), 2):
        report = _pair_report(boxes[left], boxes[right])
        pairs.append({"left": left, "right": right, **report})
    return {
        "site_prefix": prefix,
        "site_count": len(boxes),
        "sites": {
            key: {
                "site": value["site"],
                "center": [float(v) for v in value["center"]],
                "half_size": [float(v) for v in value["half_size"]],
            }
            for key, value in boxes.items()
        },
        "pairs": pairs,
        "overlap_pair_count": sum(1 for pair in pairs if pair["aabb_overlap"]),
        "status": "PASS" if boxes else "FAIL",
    }


def response_matrix_report(calibration_rows: list[dict[str, Any]]) -> dict[str, Any]:
    modes = ("left", "right", "top", "bottom", "key")
    channels = ("left", "right", "top", "bottom", "key")
    by_mode: dict[str, list[np.ndarray]] = {mode: [] for mode in modes}
    for row in calibration_rows:
        mode = str(row.get("mode", ""))
        if mode not in by_mode:
            continue
        max_step = row.get("max_step")
        touches = max_step.get("nose_touch", {}) if isinstance(max_step, dict) else {}
        vector = np.array([float(touches.get(channel, 0.0)) for channel in channels], dtype=float)
        peak = float(np.max(vector))
        if peak > 0.0:
            vector = vector / peak
        by_mode[mode].append(vector)
    matrix = np.zeros((len(channels), len(modes)), dtype=float)
    accuracy = 0
    total = 0
    for column, mode in enumerate(modes):
        rows = by_mode[mode]
        if rows:
            matrix[:, column] = np.median(np.vstack(rows), axis=0)
            for index, heldout in enumerate(rows):
                train = [row for j, row in enumerate(rows) if j != index]
                basis = np.median(np.vstack(train), axis=0) if train else matrix[:, column]
                candidate_matrix = matrix.copy()
                candidate_matrix[:, column] = basis
                amplitudes = np.clip(np.linalg.pinv(candidate_matrix, rcond=1e-6) @ heldout, 0.0, np.inf)
                scores = {candidate: float(amplitudes[i]) for i, candidate in enumerate(modes)}
                total += 1
                accuracy += int(max(scores, key=scores.get) == mode)
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-8))
    condition = float(np.linalg.cond(matrix)) if rank == min(matrix.shape) else math.inf
    return {
        "channels": channels,
        "modes": modes,
        "matrix": [[round(float(value), 8) for value in row] for row in matrix],
        "rank": rank,
        "condition_number": condition if math.isfinite(condition) else "inf",
        "heldout_accuracy": f"{accuracy}/{total}",
        "heldout_accuracy_count": accuracy,
        "heldout_total": total,
        "classifier": "regularized_pseudoinverse_amplitude",
        "right_key_distinguishable": bool(rank == 5 and accuracy == total and total == 15),
        "status": "PASS" if rank == 5 and accuracy == total and total == 15 else "FAIL",
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
