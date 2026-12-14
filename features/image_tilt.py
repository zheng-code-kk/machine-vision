"""Estimate tilt from long near-horizontal or near-vertical lines."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _horizontal_line_angle(gray):
    height, width = gray.shape
    dy, dx = np.gradient(gray)
    strength = np.hypot(dx, dy)
    candidates = (np.abs(dy) >= 2.5 * np.abs(dx)) & (strength >= max(8, np.quantile(strength, 0.90)))
    # 只看画面内的参照线，避开边框和窄边上的纹理。
    candidates[:height // 8] = False
    candidates[height - height // 8:] = False
    candidates[:, :width // 16] = False
    candidates[:, width - width // 16:] = False
    y, x = np.nonzero(candidates)
    minimum_support = 0.42 * width
    if len(x) < minimum_support:
        return None
    normal_angles = np.rad2deg(np.arctan(-dx[y, x] / dy[y, x]))

    lines = []
    for angle in np.arange(-12.0, 12.1, 0.5):
        aligned = np.abs(normal_angles - angle) <= 14
        if aligned.sum() < minimum_support:
            continue
        indices = np.flatnonzero(aligned)
        intercepts = y[indices] - np.tan(np.deg2rad(angle)) * (x[indices] - width / 2)
        bins = np.rint(intercepts / 2).astype(int)
        positions, counts = np.unique(bins, return_counts=True)
        for position in positions[np.argsort(counts)[-4:]]:
            support = indices[bins == position]
            columns = np.unique(x[support])
            if len(columns) >= minimum_support and np.ptp(columns) >= 0.60 * width:
                lines.append((len(columns), angle, support))
    if not lines:
        return None
    count, angle, support = max(lines, key=lambda line: (line[0], -abs(line[1])))
    if any(other_count >= 0.88 * count and abs(other_angle - angle) > 2
           for other_count, other_angle, _ in lines):
        return None
    slope = np.polyfit(x[support], y[support], 1)[0]
    return float(np.rad2deg(np.arctan(slope)))


def estimate_tilt(image: Image.Image) -> float | None:
    """返回近水平或近垂直参照线估计的角度，缺少一致依据时返回空值。"""
    scale = min(1.0, 160 / max(image.size))
    size = tuple(round(side * scale) for side in image.size)
    if min(size) < 24:
        return None
    gray = np.asarray(image.convert("L").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)
    horizontal = _horizontal_line_angle(gray)
    vertical = _horizontal_line_angle(gray.T)
    if horizontal is None:
        return None if vertical is None else -vertical
    if vertical is None:
        return horizontal
    return (horizontal - vertical) / 2 if abs(horizontal + vertical) <= 2.0 else None


def tilt_penalty(image: Image.Image) -> float:
    tilt = estimate_tilt(image)
    if tilt is None:
        return 0.0
    return float(np.clip((abs(tilt) - 3) / 7, 0.0, 1.0))
