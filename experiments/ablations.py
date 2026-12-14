"""单视角消融实验。通过python -m experiments运行。"""

import numpy as np
from PIL import Image

from core.clip_ranker import _full_image_sharpness, _standardize, apply_penalties
from features.image_features import _gray, _laplacian
from features.image_tilt import tilt_penalty
from features.subject_features import _foreground_mask, _subject_interior, subject_motion_blur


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


def subject_quality(image: Image.Image, laplacian: np.ndarray) -> tuple[float | None, float | None]:
    """返回主体清晰度和完整度。定位不可靠时没有观测值。"""
    mask = _foreground_mask(image)
    if mask is None:
        return None, None
    y, x = np.nonzero(mask)
    width, height = x.max() - x.min() + 1, y.max() - y.min() + 1
    contact = max(mask[0].sum() / width, mask[-1].sum() / width,
                  mask[:, 0].sum() / height, mask[:, -1].sum() / height)
    inner = _subject_interior(mask, image.size)
    if inner.sum() < 64:
        return None, None
    sharpness = float(np.log10(1.0 + laplacian[inner].var()))
    return sharpness, float(1.0 - contact) if contact >= 0.10 else 1.0


def blend_scores(clip, full, subject, completeness):
    """只在有可比较的可靠主体时，分出全图清晰度的10个百分点。"""
    full_score = _standardize(full)
    subject_score = full_score.copy()
    usable = np.isfinite(subject)
    if usable.sum() >= 2 and np.ptp(subject[usable]) > 1e-8:
        values = subject[usable]
        subject_score[usable] = ((values - values.mean()) / max(values.std(), 0.10)).clip(-2, 2)
    else:
        usable[:] = False
    # 无可靠测量时不扣分，但保留缺失状态，避免对外声称主体完整。
    crop_penalty = np.where(np.isfinite(completeness), 1.0 - completeness, 0.0)
    score = (0.475 * _standardize(clip) + 0.375 * full_score + 0.10 * subject_score
             - 0.05 * crop_penalty)
    return score, usable


def blend_composition(base, framing):
    """对可信主体的过小占比和过窄边距分别施加至多2.5%的扣分。"""
    geometry = np.asarray([item if item is not None else (np.nan, np.nan) for item in framing])
    usable = np.isfinite(geometry).all(axis=1)
    if usable.sum() < 2:
        return base, np.zeros_like(usable)

    area, margin = geometry[usable].T
    area_penalty = 1.0 - np.minimum(area / 0.25, 1.0)
    margin_penalty = 1.0 - np.minimum(margin / 0.05, 1.0)
    scores = 0.95 * base
    scores[usable] -= 0.025 * (area_penalty + margin_penalty)
    return scores, usable


def score_ablation(images, clip, mode, penalty_flags):
    if mode == "clip":
        return _subject_scores(images, clip)
    full = np.asarray([_full_image_sharpness(image) for image in images])
    base = 0.5 * _standardize(clip) + 0.5 * _standardize(full)
    if mode == "clip_composition":
        scores, used = blend_composition(base, [subject_framing(image) for image in images])
    elif mode == "clip_edge_clutter":
        clutter = np.asarray([edge_clutter(image) for image in images])
        scores, used = 0.95 * base - 0.05 * clutter, clutter > 0
    elif mode == "clip_full":
        scores, used = base, np.zeros(len(images), dtype=bool)
    else:
        if mode == "clip_motion_blur":
            strengths = {"motion_blur_penalized": np.array([subject_motion_blur(im) or 0.0 for im in images])}
        else:
            strengths = {"tilt_penalized": np.array([tilt_penalty(im) for im in images])}
        scores, used = apply_penalties(base, strengths, penalty_flags)
    if penalty_flags is not None:
        if mode == "clip_composition":
            penalty_flags["subject_composition_used"] = used
        elif mode == "clip_edge_clutter":
            penalty_flags["edge_clutter_penalized"] = used
    return scores, used, None


def _subject_scores(images, clip):
    full, subject, completeness = [], [], []
    for image in images:
        laplacian = _laplacian(_gray(np.asarray(image, dtype=np.float32)))
        full.append(float(np.log10(1.0 + laplacian.var())))
        local, coverage = subject_quality(image, laplacian)
        subject.append(np.nan if local is None else local)
        completeness.append(coverage)
    completeness = np.asarray(completeness, dtype=float)
    scores, usable = blend_scores(clip, np.asarray(full), np.asarray(subject), completeness)
    return scores, usable, completeness


def describe(mode, first):
    if mode == "clip":
        sharpness = "全图与主体清晰度" if first["subject_sharpness_used"] else "全图清晰度"
        if "subject_completeness" not in first:
            return f"排序结合了CLIP选片分和{sharpness}。主体定位不可靠，未评估完整度。"
        return f"排序结合了CLIP选片分、{sharpness}和主体完整度。"
    return {
        "clip_full": "该图的CLIP选片分和全图清晰度加权后最高。",
        "clip_composition": "排序还考虑了可测的主体占比和边距。",
        "clip_edge_clutter": "排序还考虑了边缘干扰扣分。",
        "clip_motion_blur": "排序还考虑了可靠主体内的方向性拖影。",
        "clip_tilt": "排序还考虑了可信参照线显示的明显倾斜。",
    }[mode]


def add_options(mode):
    mode.add_argument("--subject", dest="ranking_input", action="store_const", const="clip",
                      help="主体清晰度和完整度实验")
    mode.add_argument("--full-sharpness", dest="ranking_input", action="store_const", const="clip_full",
                      help="CLIP和全图清晰度各占50%%")
    mode.add_argument("--composition", dest="ranking_input", action="store_const", const="clip_composition",
                      help="低权重加入主体占比和边距")
    mode.add_argument("--edge-clutter", dest="ranking_input", action="store_const", const="clip_edge_clutter",
                      help="对局部突兀的画框边缘施加最多5%%的扣分")
    mode.add_argument("--motion-blur", dest="ranking_input", action="store_const", const="clip_motion_blur",
                      help="对可靠主体内的明显方向性拖影施加最多5%%的扣分")
    mode.add_argument("--tilt", dest="ranking_input", action="store_const", const="clip_tilt",
                      help="用较长的近水平或近垂直参照线检查倾斜，最多扣5%%")
