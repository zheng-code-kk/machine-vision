#!/usr/bin/env python3
"""一键执行B分工：划分、提取特征、生成偏好对和训练场景标签模板。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from prepare_candidates import prepare_candidates
from project_paths import DATA_DIR, ROOT_DIR
from split_dataset import visible_group_dirs


def run(command: list[str]) -> None:
    print("执行：", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="划分20组图片，生成可供小组模型使用的特征表和偏好对。")
    parser.add_argument("source", type=Path, help="包含20个原始组文件夹的目录")
    parser.add_argument("output", nargs="?", type=Path, default=DATA_DIR, help="数据输出目录，默认是仓库下的data")
    parser.add_argument("--seed", type=int, default=2026, help="固定划分随机种子")
    parser.add_argument("--copy-mode", choices=("copy", "symlink"), default="copy")
    source_labels = parser.add_mutually_exclusive_group()
    source_labels.add_argument("--preferences", type=Path,
                               help="使用原图选择清单（group_id,preferred_image）并统一导出")
    source_labels.add_argument("--testa-gt", action="store_true",
                               help="按testA说明保留每组GT作为选中候选，统一像素量和编码")
    args = parser.parse_args()

    here = ROOT_DIR
    py = sys.executable
    source = args.source
    preferences = []
    if args.preferences is not None or args.testa_gt:
        if args.output.exists():
            parser.error("统一导出需要一个新的输出目录，请指定output。")
        if len(visible_group_dirs(source)) != 20:
            parser.error("原图目录必须包含20个组文件夹。")
        prepared = args.output / "prepared"
        try:
            prepare_candidates(source, args.preferences, prepared)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        source = prepared / "groups"
        preferences = ["--preferences", str(prepared / "preferences.csv")]
    run([py, str(here / "split_dataset.py"), str(source), str(args.output),
         "--seed", str(args.seed), "--copy-mode", args.copy_mode])
    for split in ("train", "val"):
        images = str(args.output / f"{split}_groups")
        table = str(args.output / f"{split}_features.csv")
        if preferences:
            run([py, str(here / "features.py"), "--image-dir", images, "--out", table])
        else:
            run([py, str(here / "feature_extractor.py"), images, table])
    run([py, str(here / "make_pairs.py"), str(args.output / "train_features.csv"),
         str(args.output / "train_pairs.csv"), *preferences])
    run([py, str(here / "prepare_scene_labels.py"), str(args.output / "train_groups"),
         str(args.output / "train_scene_labels.csv")])
    print("自动化步骤完成。请人工填写train_scene_labels.csv，并运行校验命令。")


if __name__ == "__main__":
    main()
