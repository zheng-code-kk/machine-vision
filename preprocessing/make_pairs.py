#!/usr/bin/env python3
"""从训练特征表生成GT胜过同组其他图片的偏好对。"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from preprocessing.prepare_candidates import load_preferences, preferred_candidate


def build_pairs(feats, pairs, winner_col="winner", loser_col="loser") -> tuple[list[int], list[int]]:
    """把偏好对中的组名和文件名转换为特征表的行号。"""
    idx = {(str(r.group_id), str(r.image_name)): i for i, r in enumerate(feats.itertuples())}
    win, lose, bad = [], [], 0
    for r in pairs.itertuples():
        g = str(getattr(r, "group_id"))
        k_w = (g, str(getattr(r, winner_col)))
        k_l = (g, str(getattr(r, loser_col)))
        if k_w not in idx or k_l not in idx:
            bad += 1
            continue
        win.append(idx[k_w])
        lose.append(idx[k_l])
    if not win:
        raise ValueError("没有一条偏好对能对上特征表的 (group_id, image_name)，请检查文件名是否一致")
    if bad:
        print(f"[警告] {bad} 条偏好对在特征表中找不到对应图片，已跳过")
    return win, lose


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自动生成训练偏好对。")
    parser.add_argument("train_features", type=Path, help="train_features.csv路径")
    parser.add_argument("output_csv", type=Path, help="train_pairs.csv输出路径")
    parser.add_argument("--preferences", type=Path, help="独立的选中图清单")
    return parser.parse_args()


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
