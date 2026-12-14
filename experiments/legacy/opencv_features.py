#!/usr/bin/env python3
"""历史OpenCV特征对照，单独输出CSV。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from features.image_features import list_images
from preprocessing.split_dataset import visible_group_dirs

OPENCV_COLUMNS = [
    "group_id", "image_name", "sharpness", "exposure", "contrast",
    "saliency_ratio", "brightness", "saturation", "edge_density",
    "underexposed_ratio", "overexposed_ratio", "width", "height",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量提取每张图片的质量与构图特征。")
    parser.add_argument("groups_dir", type=Path, help="train_groups或val_groups目录")
    parser.add_argument("output_csv", type=Path, help="输出CSV路径")
    return parser.parse_args()


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def spectral_residual_saliency(gray: np.ndarray) -> np.ndarray:
    """轻量频谱残差显著图，不依赖opencv-contrib。"""
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    fft = np.fft.fft2(small)
    log_amplitude = np.log(np.abs(fft) + 1e-8)
    phase = np.angle(fft)
    average = cv2.blur(log_amplitude, (3, 3))
    residual = log_amplitude - average
    reconstructed = np.fft.ifft2(np.exp(residual + 1j * phase))
    saliency = np.abs(reconstructed) ** 2
    saliency = cv2.GaussianBlur(saliency.astype(np.float32), (9, 9), 2.5)
    return cv2.normalize(saliency, None, 0.0, 1.0, cv2.NORM_MINMAX)


def extract_features(image: np.ndarray) -> dict[str, float | int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = gray.shape

    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    exposure = float(max(0.0, 1.0 - abs(brightness - 127.5) / 127.5))
    saturation = float(hsv[:, :, 1].mean() / 255.0)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.count_nonzero(edges) / edges.size)
    underexposed_ratio = float(np.mean(gray < 25))
    overexposed_ratio = float(np.mean(gray > 230))

    saliency = spectral_residual_saliency(gray)
    threshold = max(float(saliency.mean() + saliency.std()), 0.35)
    saliency_ratio = float(np.mean(saliency >= threshold))

    return {
        "sharpness": round(sharpness, 6),
        "exposure": round(exposure, 6),
        "contrast": round(contrast, 6),
        "saliency_ratio": round(saliency_ratio, 6),
        "brightness": round(brightness, 6),
        "saturation": round(saturation, 6),
        "edge_density": round(edge_density, 6),
        "underexposed_ratio": round(underexposed_ratio, 6),
        "overexposed_ratio": round(overexposed_ratio, 6),
        "width": width,
        "height": height,
    }


def iter_images(groups_dir: Path):
    for group_dir in visible_group_dirs(groups_dir):
        for name in list_images(str(group_dir)):
            yield group_dir.name, group_dir / name


def main() -> None:
    args = parse_args()
    if not args.groups_dir.is_dir():
        raise NotADirectoryError(f"图片组目录不存在：{args.groups_dir}")

    fieldnames = OPENCV_COLUMNS
    rows = [
        {"group_id": group_id, "image_name": image_path.name,
         **extract_features(read_image(image_path))}
        for group_id, image_path in iter_images(args.groups_dir)
    ]

    if not rows:
        raise RuntimeError("没有成功读取任何图片。")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"已提取{len(rows)}张图片，输出：{args.output_csv}")


if __name__ == "__main__":
    main()
