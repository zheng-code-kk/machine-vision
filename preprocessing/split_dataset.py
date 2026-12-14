#!/usr/bin/env python3
"""将20个原始图片组固定划分为15组训练集和5组验证集。"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="固定划分图片组，并保存可复现的划分清单。")
    parser.add_argument("source", type=Path, help="包含20个组文件夹的原始数据目录")
    parser.add_argument("output", type=Path, help="输出目录")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子，默认2026")
    parser.add_argument("--train-count", type=int, default=15, help="训练组数，默认15")
    parser.add_argument("--copy-mode", choices=("copy", "symlink"), default="copy",
                        help="复制文件或创建符号链接，默认copy")
    return parser.parse_args()


def visible_group_dirs(source: Path) -> list[Path]:
    return sorted(
        (p for p in source.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name.lower(),
    )


def place_group(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"目标已存在，为避免覆盖请先更换输出目录：{dst}")
    if mode == "copy":
        shutil.copytree(src, dst)
    else:
        dst.symlink_to(src.resolve(), target_is_directory=True)


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"原始数据目录不存在：{source}")

    groups = visible_group_dirs(source)
    if len(groups) != 20:
        raise ValueError(f"应检测到20个组文件夹，实际检测到{len(groups)}个：{source}")
    if not 0 < args.train_count < len(groups):
        raise ValueError("train-count必须大于0且小于组数。")

    shuffled = groups.copy()
    random.Random(args.seed).shuffle(shuffled)
    train_names = {p.name for p in shuffled[: args.train_count]}

    train_dir = args.output / "train_groups"
    val_dir = args.output / "val_groups"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    for group in groups:
        split = "train" if group.name in train_names else "val"
        target_root = train_dir if split == "train" else val_dir
        place_group(group, target_root / group.name, args.copy_mode)
        manifest_rows.append({"group_id": group.name, "split": split})

    manifest = args.output / "split_manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group_id", "split"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"划分完成：训练集{args.train_count}组，验证集{len(groups)-args.train_count}组")
    print(f"划分清单：{manifest}")


if __name__ == "__main__":
    main()
