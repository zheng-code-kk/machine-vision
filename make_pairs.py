#!/usr/bin/env python3
"""从训练特征表生成GT胜过同组其他图片的偏好对。"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from prepare_candidates import load_preferences, preferred_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自动生成训练偏好对。")
    parser.add_argument("train_features", type=Path, help="train_features.csv路径")
    parser.add_argument("output_csv", type=Path, help="train_pairs.csv输出路径")
    parser.add_argument("--preferences", type=Path, help="独立的选中图清单")
    return parser.parse_args()


def is_gt(filename: str) -> bool:
    return Path(filename).stem.casefold() == "gt"


def main() -> None:
    args = parse_args()
    with args.train_features.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"group_id", "image_name"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("train_features.csv必须包含group_id和image_name列。")
        grouped: dict[str, list[str]] = defaultdict(list)
        for row in reader:
            grouped[row["group_id"]].append(row["image_name"])

    preferences = load_preferences(args.preferences) if args.preferences is not None else None
    pairs: list[dict[str, object]] = []
    for group_id in sorted(grouped):
        names = grouped[group_id]
        if preferences is None:
            gt_names = [name for name in names if is_gt(name)]
            if len(gt_names) != 1:
                raise ValueError(f"{group_id}应且只能有一个GT图片，实际为{gt_names}")
            winner = gt_names[0]
        else:
            winner = preferred_candidate(group_id, names, preferences)
        for loser in sorted(name for name in names if name != winner):
            pairs.append({
                "group_id": group_id,
                "winner": winner,
                "loser": loser,
                "label": 1,
            })

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group_id", "winner", "loser", "label"],
        )
        writer.writeheader()
        writer.writerows(pairs)
    print(f"已生成{len(pairs)}个偏好对，输出：{args.output_csv}")


if __name__ == "__main__":
    main()
