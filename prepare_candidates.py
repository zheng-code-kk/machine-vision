"""从同批候选原图统一导出，并另存选中图清单。"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from split_dataset import visible_group_dirs


def load_preferences(path: Path) -> dict[str, str]:
    preferences = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"group_id", "preferred_image"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}必须包含group_id和preferred_image两列。")
        for row in rows:
            group = row["group_id"]
            preferred = row["preferred_image"]
            if not group or not preferred or group in preferences:
                raise ValueError(f"{path}第{rows.line_num}行缺少标注或组名重复。")
            preferences[group] = preferred
    if not preferences:
        raise ValueError(f"{path}没有选中图标注。")
    return preferences


def prepare_candidates(source: Path, preferences_path: Path, output: Path) -> None:
    from PIL import Image, ImageOps

    from features import list_images

    source = source.resolve()
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError("统一导出的目标目录必须在原图目录之外。")
    if output.exists():
        raise FileExistsError(f"统一导出的目录已存在：{output}")

    groups = visible_group_dirs(source)
    preferences = load_preferences(preferences_path)
    if set(preferences) != {group.name for group in groups}:
        raise ValueError("选中图清单的组名必须与原图目录中的组名一致。")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".candidate-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "export"
        groups_dir = staged / "groups"
        groups_dir.mkdir(parents=True)
        with (staged / "preferences.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["group_id", "preferred_image"])
            for group in groups:
                names = list_images(str(group))
                preferred = preferences[group.name]
                if len(names) < 2 or preferred not in names:
                    raise ValueError(f"{group.name}至少需要两张候选图，且选中图必须在候选中：{preferred}")

                # 文件名和位置只取决于候选集合及组名，与标注无关。
                random.Random(group.name).shuffle(names)
                target = groups_dir / group.name
                target.mkdir()
                for index, name in enumerate(names, start=1):
                    output_name = f"img_{index:04d}.jpg"
                    with Image.open(group / name) as image:
                        rgb = ImageOps.exif_transpose(image).convert("RGB")
                        rgb.thumbnail((720, 720), Image.Resampling.LANCZOS)
                        rgb.save(target / output_name, format="JPEG", quality=90, subsampling=2)
                    if name == preferred:
                        writer.writerow([group.name, output_name])
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="每组一个文件夹的原图目录")
    parser.add_argument("preferences", type=Path, help="含group_id、preferred_image的原图标注CSV")
    parser.add_argument("output", type=Path, help="用于生成groups/和preferences.csv的新目录")
    args = parser.parse_args()
    prepare_candidates(args.source, args.preferences, args.output)
