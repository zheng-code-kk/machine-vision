"""从同批候选原图统一导出，并另存选中图清单。"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from preprocessing.split_dataset import visible_group_dirs


def resize_testa_image(rgb):
    # 同一像素预算，保持宽高比，小图不放大。
    from PIL import Image

    scale = min(1.0, math.sqrt(192**2 / (rgb.width * rgb.height)))
    size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    return rgb.resize(size, Image.Resampling.LANCZOS)


def save_candidate_jpeg(rgb, destination):
    rgb.info.clear()
    rgb.save(destination, format="JPEG", quality=90, subsampling=2)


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


def preferred_candidate(group_id: str, names: list[str], preferences: dict[str, str] | None,
                        *, allow_unlabeled: bool = False) -> str | None:
    """所有入口共用真值规则。仅预测时允许无GT，显式清单始终要求有效标注。"""
    from features.image_features import find_gt

    legacy_files = find_gt(names)
    if preferences is None:
        if len(legacy_files) > 1:
            raise ValueError(f"{group_id}包含多个GT文件：{legacy_files}")
        if legacy_files:
            return legacy_files[0]
        if allow_unlabeled:
            return None
        raise ValueError(f"{group_id}缺少GT图片，请提供一张GT图片或指定选中图清单。")
    if legacy_files:
        raise ValueError(f"{group_id}的候选集中仍有旧GT副本：{legacy_files}。请使用统一导出的候选图。")
    preferred = preferences.get(group_id)
    if preferred is None or preferred not in names:
        raise ValueError(f"{group_id}的选中图在清单中缺失或不在候选图中：{preferred}")
    return preferred


def prepare_candidates(source: Path, preferences_path: Path | None, output: Path) -> None:
    """选片清单存在时使用原图文件名，否则以testA中的GT作为选中候选。"""
    from PIL import Image, ImageOps

    from features.image_features import list_images

    source = source.resolve()
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError("统一导出的目标目录必须在原图目录之外。")
    if output.exists():
        raise FileExistsError(f"统一导出的目录已存在：{output}")

    groups = visible_group_dirs(source)
    preferences = load_preferences(preferences_path) if preferences_path is not None else None
    if preferences is not None and set(preferences) != {group.name for group in groups}:
        raise ValueError("选中图清单的组名必须与原图目录中的组名一致。")

    candidates = {}
    for group in groups:
        names = list_images(str(group), exclude_gt=preferences is not None)
        preferred = preferred_candidate(group.name, names, preferences)
        if len(names) < 2:
            raise ValueError(f"{group.name}至少需要两张候选原图。")
        candidates[group] = names, preferred

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".candidate-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "export"
        groups_dir = staged / "groups"
        groups_dir.mkdir(parents=True)
        with (staged / "preferences.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["group_id", "preferred_image"])
            for group, (names, preferred) in candidates.items():
                # 文件名和位置只取决于候选集合及组名，与标注无关。
                random.Random(group.name).shuffle(names)
                target = groups_dir / group.name
                target.mkdir()
                for index, name in enumerate(names, start=1):
                    output_name = f"img_{index:04d}.jpg"
                    with Image.open(group / name) as image:
                        rgb = ImageOps.exif_transpose(image).convert("RGB")
                        if preferences is None:
                            rgb = resize_testa_image(rgb)
                        else:
                            rgb.thumbnail((720, 720), Image.Resampling.LANCZOS)
                        save_candidate_jpeg(rgb, target / output_name)
                    if name == preferred:
                        writer.writerow([group.name, output_name])
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="每组一个文件夹的原图目录")
    parser.add_argument("preferences", type=Path, nargs="?", help="含group_id、preferred_image的原图标注CSV")
    parser.add_argument("output", type=Path, help="用于生成groups/和preferences.csv的新目录")
    parser.add_argument("--testa-gt", action="store_true", help="用testA各组的GT作为选中的候选图")
    args = parser.parse_args()
    if args.testa_gt == (args.preferences is not None):
        parser.error("请在原图标注CSV与--testa-gt中选用一种标注来源。")
    prepare_candidates(args.source, args.preferences, args.output)
