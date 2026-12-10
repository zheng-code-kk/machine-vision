"""估计可信前景的局部细节和构图特征。"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageCms, ImageFilter


_LAB = ImageCms.buildTransform(
    ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), "RGB", "LAB"
)
_NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _components(mask):
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        pending = [remaining.pop()]
        component = []
        while pending:
            y, x = pending.pop()
            component.append((y, x))
            for dy, dx in _NEIGHBORS:
                neighbor = (y + dy, x + dx)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        yield np.asarray(component)


def _dominant_region(distance, threshold):
    raw = Image.fromarray((distance > threshold).astype(np.uint8) * 255)
    opened = raw.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    candidate = np.asarray(opened.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))) > 0
    if candidate.mean() > 0.65:
        return None

    regions = [coords for coords in _components(candidate) if 0.05 <= len(coords) / candidate.size <= 0.60]
    if not regions:
        return None
    primary = max(regions, key=lambda coords: (distance[tuple(coords.T)] - threshold).clip(min=0).sum())
    if len(primary) < 0.60 * candidate.sum():
        return None
    mask = np.zeros_like(candidate)
    mask[tuple(primary.T)] = True
    return mask


def _foreground_mask(image: Image.Image):
    scale = min(1.0, 160 / max(image.size))
    width, height = (round(side * scale) for side in image.size)
    if min(width, height) < 12:
        return None
    small = image.resize((width, height), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(1.1))
    lab = np.asarray(ImageCms.applyTransform(small, _LAB), dtype=np.float64)
    lab[..., 0] *= 100 / 255
    rim = max(1, round(min(width, height) * 0.03))
    border = np.concatenate((lab[:rim].reshape(-1, 3), lab[-rim:].reshape(-1, 3),
                             lab[rim:-rim, :rim].reshape(-1, 3), lab[rim:-rim, -rim:].reshape(-1, 3)))
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    border_distance = np.linalg.norm(border - background, axis=1)
    median = np.median(border_distance)
    threshold = max(9.0, float(median + 3 * np.median(np.abs(border_distance - median))))
    mask = _dominant_region(distance, threshold)
    if mask is None:
        return None

    # 背景条带和零散纹理容易误作主体，要求位置、边界和阈值变化下的区域都稳定。
    center = mask[height // 4:3 * height // 4, width // 4:3 * width // 4]
    edges = (mask[0], mask[-1], mask[:, 0], mask[:, -1])
    if center.sum() < 0.15 * mask.sum() or sum(edge.mean() > 0.05 for edge in edges) > 1:
        return None
    stricter = _dominant_region(distance, 1.20 * threshold)
    if stricter is None or (mask & stricter).sum() < 0.65 * (mask | stricter).sum():
        return None
    return mask


def subject_framing(image: Image.Image) -> tuple[float, float] | None:
    """返回主体外接框占画面的比例和归一化最小边距。"""
    mask = _foreground_mask(image)
    if mask is None:
        return None
    y, x = np.nonzero(mask)
    height, width = mask.shape
    left, right, top, bottom = x.min(), x.max(), y.min(), y.max()
    area = (right - left + 1) * (bottom - top + 1) / mask.size
    margin = min(left / width, (width - 1 - right) / width,
                 top / height, (height - 1 - bottom) / height)
    return float(area), float(margin)


def edge_clutter(image: Image.Image) -> float:
    """估计边缘小块相对邻域的色差。已定位主体覆盖的块不计入。"""
    grid_size = 8
    colors = np.asarray(image.resize((grid_size, grid_size), Image.Resampling.BOX), dtype=np.float64) / 255
    contrast = np.zeros((grid_size, grid_size))
    for y, x in np.ndindex(contrast.shape):
        if 0 < y < grid_size - 1 and 0 < x < grid_size - 1:
            continue
        neighbors = [colors[ny, nx]
                     for ny in range(max(0, y - 1), min(grid_size, y + 2))
                     for nx in range(max(0, x - 1), min(grid_size, x + 2))
                     if (ny, nx) != (y, x)]
        typical = np.median(neighbors, axis=0)
        contrast[y, x] = np.max(np.abs(colors[y, x] - typical))

    if contrast.max() <= 0.15:
        return 0.0
    foreground = _foreground_mask(image)
    if foreground is not None:
        coverage = Image.fromarray(foreground.astype(np.uint8) * 255)
        coverage = np.asarray(coverage.resize((grid_size, grid_size), Image.Resampling.BOX)) / 255
        contrast[coverage >= 0.25] = 0.0
    return float(np.clip((contrast.max() - 0.15) / 0.30, 0.0, 1.0))


def _subject_interior(mask, size, *, filter_size=3):
    inner = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(filter_size))
    return np.asarray(inner.resize(size, Image.Resampling.NEAREST)) > 0


def subject_motion_blur(image: Image.Image) -> float | None:
    """根据主体内不同方向的边缘宽度差，估计方向性拖影。"""
    mask = _foreground_mask(image)
    if mask is None:
        return None
    inner = _subject_interior(mask, image.size, filter_size=7)
    if inner.sum() < 64:
        return None

    gray = image.convert("L")
    dy, dx = np.gradient(np.asarray(gray, dtype=np.float64))
    by, bx = np.gradient(np.asarray(gray.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float64))
    magnitude = np.hypot(dx, dy)
    strong = inner & (magnitude >= max(6.0, float(np.quantile(magnitude[inner], 0.75))))
    angles = ((np.arctan2(dy, dx) + np.pi / 8) % np.pi) / (np.pi / 4)
    directions = angles.astype(int) % 4
    retained = []
    for direction in range(4):
        pixels = strong & (directions == direction)
        if pixels.sum() >= 20:
            projection = (dx[pixels] * bx[pixels] + dy[pixels] * by[pixels]) / magnitude[pixels]**2
            retained.append(float(np.median(np.clip(projection, 0, 1))))
    if len(retained) < 3:
        return None

    # 只有明显偏宽且各方向宽度差异大的边缘才触发扣分。
    widest = max(retained)
    width_signal = np.clip((widest - 0.75) / 0.15, 0, 1)
    directional_signal = np.clip((widest - min(retained) - 0.15) / 0.20, 0, 1)
    return float(width_signal * directional_signal)


def subject_quality(image: Image.Image, laplacian: np.ndarray) -> tuple[float | None, float]:
    """返回主体清晰度和完整度。主体不明确时返回空清晰度和中性完整度。"""
    mask = _foreground_mask(image)
    if mask is None:
        return None, 1.0
    y, x = np.nonzero(mask)
    width, height = x.max() - x.min() + 1, y.max() - y.min() + 1
    contact = max(mask[0].sum() / width, mask[-1].sum() / width,
                  mask[:, 0].sum() / height, mask[:, -1].sum() / height)
    inner = _subject_interior(mask, image.size)
    if inner.sum() < 64:
        return None, 1.0
    sharpness = float(np.log10(1.0 + laplacian[inner].var()))
    return sharpness, float(1.0 - contact) if contact >= 0.10 else 1.0
