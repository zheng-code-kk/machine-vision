"""图像特征：单张图 -> 一行数值特征。

列名即接口契约，B 的特征表、A 的训练脚本、C 的流水线都以这里为准。
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# ---------------- 图片枚举与分数对齐（全项目唯一入口） ----------------
# 之前各模块各写一套扩展名规则，再按列表下标把分数贴回文件名，会静默错位：
# 00.JPG 没被列出来 -> 名单少一项 -> 第 1 个分数贴到 01.png 上。
# 规矩：① 只在这里枚举图片；② 分数只能贴回产生它的那张表；③ 对齐前强校验。

IMG_EXTS: Tuple[str, ...] = (
    ".jpg", ".jpeg", ".jpe", ".png", ".bmp", ".webp", ".tif", ".tiff",
)


def is_image(name: str) -> bool:
    """大小写无关的图片判断：00.JPG 与 00.jpg 等价。"""
    return os.path.splitext(str(name))[1].lower() in IMG_EXTS


def is_gt(name: str) -> bool:
    """真值文件（GT.jpg / gt.JPG / GT.png），只用于评测，不参与选片。"""
    return os.path.splitext(os.path.basename(str(name)))[0].lower() == "gt"


def list_images(folder: str, exclude_gt: bool = False) -> List[str]:
    """列出文件夹里的图片文件名，排序稳定，扩展名大小写无关。"""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"文件夹不存在：{folder}")
    names = [f for f in os.listdir(folder)
             if is_image(f) and os.path.isfile(os.path.join(folder, f))]
    if exclude_gt:
        names = [f for f in names if not is_gt(f)]
    return sorted(names)


def find_gt(names: Iterable[str]) -> List[str]:
    """在文件名列表里找出真值文件，大小写无关。"""
    return [n for n in names if is_gt(n)]


def ensure_same_images(names_from_table: Sequence[str], files_on_disk: Sequence[str]) -> None:
    """校验特征表和磁盘文件是同一批图，不一致立刻报错，绝不静默错位。"""
    a = {str(n).lower() for n in names_from_table}
    b = {str(n).lower() for n in files_on_disk}
    if a == b:
        return
    raise ValueError(
        "特征表与磁盘图片不一致，不能按下标对应分数。"
        f" 仅表里有：{sorted(a - b)}；仅磁盘有：{sorted(b - a)}"
    )


def attach_scores(df: pd.DataFrame, scores: Sequence[float], score_col: str = "score") -> pd.DataFrame:
    """把分数按行贴回产生它的那张表，长度不符直接抛错。"""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if len(arr) != len(df):
        raise ValueError(
            f"分数个数 {len(arr)} 与表格行数 {len(df)} 不一致："
            "说明打分用的图片和这张表不是同一批"
        )
    out = df.copy()
    out[score_col] = arr
    return out


def rank_table(df: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """按分数降序并加 rank 列（从 1 开始）。"""
    if df.empty:
        return df.assign(**{score_col: [], "rank": []})
    out = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


FEATURE_COLUMNS: List[str] = [
    "sharpness",      # 拉普拉斯方差取对数，衡量对焦/清晰度
    "exposure",       # 平均亮度 0~1
    "contrast",       # 灰度标准差
    "saturation",     # 平均饱和度
    "colorfulness",   # Hasler 色彩丰富度（归一化）
    "saliency_ratio", # 显著区域占比
    "center_saliency",# 显著性能量落在画面中央的比例
    "edge_density",   # 强边缘像素占比
    "skin_ratio",     # 肤色像素占比，人像场景的重要线索
    "megapixels",     # 分辨率（百万像素）
    "clipping_ratio", # 过曝/欠曝像素占比
]

_MAX_SIDE = 720


def _load_rgb(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = _MAX_SIDE / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _gray(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _laplacian(g: np.ndarray) -> np.ndarray:
    p = np.pad(g, 1, mode="edge")
    return (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1])


def _grad_mag(g: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    m = np.sqrt(gx * gx + gy * gy)
    return m / (m.max() + 1e-6)


def _center_prior(shape) -> np.ndarray:
    h, w = shape
    yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    return np.exp(-(yy * yy + xx * xx) / 0.6).astype(np.float32)


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0] * 255, rgb[..., 1] * 255, rgb[..., 2] * 255
    yy = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (yy > 60)


def extract_features(path: str) -> Dict[str, float]:
    rgb = _load_rgb(path)
    g = _gray(rgb)

    lap = _laplacian(g * 255.0)
    sharpness = float(np.log10(1.0 + lap.var()))

    grad = _grad_mag(g)
    sal = grad * _center_prior(g.shape)
    sal = sal / (sal.max() + 1e-6)

    thr = np.quantile(sal, 0.90)
    saliency_ratio = float((sal >= thr).mean())

    h, w = sal.shape
    cy0, cy1 = int(h * 0.25), int(h * 0.75)
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    total = sal.sum() + 1e-6
    center_saliency = float(sal[cy0:cy1, cx0:cx1].sum() / total)

    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    saturation = float(((mx - mn) / (mx + 1e-6)).mean())

    r, gg, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - gg, 0.5 * (r + gg) - b
    colorfulness = float((np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                          + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) * 100 / 255)

    return {
        "sharpness": sharpness,
        "exposure": float(g.mean()),
        "contrast": float(g.std()),
        "saturation": saturation,
        "colorfulness": colorfulness,
        "saliency_ratio": saliency_ratio,
        "center_saliency": center_saliency,
        "edge_density": float((grad > 0.12).mean()),
        "skin_ratio": float(_skin_mask(rgb).mean()),
        "megapixels": float(rgb.shape[0] * rgb.shape[1] / 1e6),
        "clipping_ratio": float(((g < 0.02) | (g > 0.98)).mean()),
    }


def extract_folder(root: str, group_col: str = "group_id", exclude_gt: bool = False) -> pd.DataFrame:
    """遍历 root 下的 group 子文件夹（或直接是图片），输出特征表。

    图片判定统一走 is_image()，扩展名大小写无关（00.JPG 也会被收进来）。
    exclude_gt=True 时跳过 GT.jpg：真值是答案，不能当候选图。
    """
    rows = []
    entries = sorted(os.listdir(root))
    subdirs = [d for d in entries if os.path.isdir(os.path.join(root, d))]
    if subdirs:
        for d in subdirs:
            for f in sorted(os.listdir(os.path.join(root, d))):
                if is_image(f) and not (exclude_gt and is_gt(f)):
                    rec = {group_col: d, "image_name": f}
                    rec.update(extract_features(os.path.join(root, d, f)))
                    rows.append(rec)
    else:
        for f in entries:
            if is_image(f) and not (exclude_gt and is_gt(f)):
                rec = {group_col: os.path.basename(os.path.abspath(root)), "image_name": f}
                rec.update(extract_features(os.path.join(root, f)))
                rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="提取图像特征")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default="features.csv")
    args = ap.parse_args()

    df = extract_folder(args.image_dir)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} 张图 -> {args.out}")
    print(df.head())