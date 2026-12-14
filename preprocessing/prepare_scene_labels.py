#!/usr/bin/env python3
"""为15组训练集生成场景人工标注模板，并校验已填写标签。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from core.project_paths import DATA_DIR, TESTA_DIR
from core.ranker import SCENES
from preprocessing.split_dataset import visible_group_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="创建或校验训练集场景标签表。")
    parser.add_argument("train_groups", type=Path, help="train_groups目录")
    parser.add_argument("output_csv", type=Path, help="train_scene_labels.csv路径")
    parser.add_argument("--validate", action="store_true", help="校验现有标签，不创建模板")
    return parser.parse_args()


def group_ids(train_groups: Path) -> list[str]:
    if train_groups.resolve() == TESTA_DIR.resolve():
        with (DATA_DIR / "split_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            selected = {row["group_id"] for row in csv.DictReader(stream) if row["split"] == "train"}
        return sorted(group.name for group in visible_group_dirs(train_groups) if group.name in selected)
    return sorted(group.name for group in visible_group_dirs(train_groups))


def validate(path: Path, expected: list[str]) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    actual = [row.get("group_id", "") for row in rows]
    if actual != expected:
        raise ValueError("group_id与train_groups不一致或顺序不一致。")
    invalid = [row for row in rows if row.get("scene") not in SCENES]
    if invalid:
        raise ValueError(f"存在空白或非法场景标签：{invalid}")
    for row in rows:
        secondary = (row.get("secondary_scene") or "").strip()
        if secondary and (secondary not in SCENES or secondary == row["scene"]):
            raise ValueError(f"{row['group_id']}的次场景无效或与主场景重复：{secondary}")
    print(f"校验通过：{len(rows)}组训练场景均已标注。")


def main() -> None:
    args = parse_args()
    if not args.train_groups.is_dir():
        raise NotADirectoryError(f"训练集目录不存在：{args.train_groups}")
    groups = group_ids(args.train_groups)
    if len(groups) != 15:
        raise ValueError(f"应有15个训练组，实际为{len(groups)}个。")
    if args.validate:
        validate(args.output_csv, groups)
        return
    if args.output_csv.exists():
        raise FileExistsError(f"为避免覆盖人工标注，文件已存在：{args.output_csv}")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group_id", "scene", "secondary_scene"])
        writer.writeheader()
        writer.writerows({"group_id": group_id, "scene": ""} for group_id in groups)
    print(f"已生成标注模板：{args.output_csv}")
    print("请逐组查看图片，填写主场景scene和可选的次场景secondary_scene。")
    print(f"场景可选：{'、'.join(SCENES)}。")
    print("注意：不得为val_groups生成或填写场景标签。")


if __name__ == "__main__":
    main()
