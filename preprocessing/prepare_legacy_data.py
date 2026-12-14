#!/usr/bin/env python3
"""准备手工特征模型的训练和验证数据。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from core.project_paths import ROOT_DIR
from preprocessing.prepare_candidates import prepare_candidates
from preprocessing.split_dataset import visible_group_dirs


def run(module: str, *args: str | Path) -> None:
    command = [sys.executable, "-m", module, *map(str, args)]
    print("执行：", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="为手工特征模型划分训练集和验证集，生成特征表、偏好对及场景标注模板。")
    parser.add_argument("source", type=Path, help="包含20个原始组文件夹的目录")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT_DIR / "data-local", help="生成到独立的data-local目录")
    parser.add_argument("--seed", type=int, default=2026, help="固定划分随机种子")
    parser.add_argument("--copy-mode", choices=("copy", "symlink"), default="copy")
    source_labels = parser.add_mutually_exclusive_group()
    source_labels.add_argument("--preferences", type=Path,
                               help="使用原图选择清单（group_id,preferred_image）并统一导出")
    source_labels.add_argument("--testa-gt", action="store_true",
                               help="按testA说明保留每组GT作为选中候选，统一像素量和编码")
    args = parser.parse_args()

    source = args.source
    preferences = []
    if args.output.exists():
        parser.error("请选择新的输出目录，避免覆盖现有划分与标注。")
    if args.preferences is not None or args.testa_gt:
        if len(visible_group_dirs(source)) != 20:
            parser.error("原图目录必须包含20个组文件夹。")
        prepared = args.output / "prepared"
        try:
            prepare_candidates(source, args.preferences, prepared)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        source = prepared / "groups"
        preferences = ["--preferences", prepared / "preferences.csv"]
    run("preprocessing.split_dataset", source, args.output, "--seed", str(args.seed), "--copy-mode", args.copy_mode)
    for split in ("train", "val"):
        run("features.image_features", "--image-dir", args.output / f"{split}_groups",
            "--out", args.output / f"{split}_features.csv")
    run("preprocessing.make_pairs", args.output / "train_features.csv", args.output / "train_pairs.csv", *preferences)
    labels = args.output / "train_scene_labels.csv"
    run("preprocessing.prepare_scene_labels", args.output / "train_groups", labels)
    print(f"已生成场景标注模板，请填写并校验 {labels}。")


if __name__ == "__main__":
    main()
