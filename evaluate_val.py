"""按划分清单评测留出组，支持独立的选中图清单。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from features import find_gt, list_images
from pipeline import run_pipeline
from prepare_candidates import load_preferences, preferred_candidate
from project_paths import DATA_DIR, MODEL_PATH, ROOT_DIR


def evaluate_5_groups(
    data_dir: Path = DATA_DIR,
    model_path: Path | None = None,
    preferences_path: Path | None = None,
) -> None:
    manifest = pd.read_csv(data_dir / "split_manifest.csv", dtype=str, keep_default_na=False)
    val_groups = manifest.loc[manifest["split"] == "val", "group_id"].tolist()
    if not val_groups or len(set(val_groups)) != len(val_groups) or "" in val_groups:
        raise ValueError("划分清单必须包含非空且不重复的验证组。")

    exported_preferences = data_dir / "prepared" / "preferences.csv"
    prepared = exported_preferences.is_file()
    if preferences_path is None and prepared:
        preferences_path = exported_preferences
    preferences = load_preferences(preferences_path) if preferences_path is not None else None
    if model_path is None:
        model_path = MODEL_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到排序模型：{model_path}")

    val_dir = data_dir / "val_groups"
    if not val_dir.exists() and data_dir.resolve() == DATA_DIR.resolve():
        val_dir = ROOT_DIR / "val_groups"

    groups = []
    for group_id in val_groups:
        group_dir = val_dir / group_id
        names = list_images(str(group_dir))
        if preferences is None:
            gts = find_gt(names)
            if len(gts) != 1:
                raise ValueError(f"{group_id}应有一张旧版GT图片，或使用--preferences指定选中图清单。")
            preferred = gts[0]
        else:
            preferred = preferred_candidate(group_id, names, preferences)
        groups.append((group_dir, preferred))

    top1_correct = top3_correct = 0
    print(f"评测模型：{model_path.resolve()}")
    if model_path.resolve() == MODEL_PATH and data_dir.resolve() == DATA_DIR.resolve():
        print("仓库自带的5组已参与双视角模型训练，本次结果仅供自检。")
    print(f"验证组：{val_groups}")
    for group_dir, preferred in groups:
        result = run_pipeline(str(group_dir), model_path=model_path, prepared=prepared, llava_model=None)
        if "error" in result:
            raise ValueError(f"{group_dir.name}评测失败：{result['error']}")
        top1_correct += Path(result["best_image"]).name == preferred
        top3_correct += any(Path(image).name == preferred for image in result["top3"])

    total = len(groups)
    print(f"有效组数：{total}")
    print(f"Top-1准确率：{top1_correct}/{total}（{top1_correct / total:.2%}）")
    print(f"Top-3命中率：{top3_correct}/{total}（{top3_correct / total:.2%}）")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="含划分清单和验证候选组的数据目录")
    parser.add_argument("--model", type=Path, help="排序模型路径")
    parser.add_argument("--preferences", type=Path, help="选中图清单，默认读取统一导出生成的清单")
    args = parser.parse_args()
    try:
        evaluate_5_groups(args.data_dir, args.model, args.preferences)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
