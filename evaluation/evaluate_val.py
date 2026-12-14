"""按划分清单评测留出组，支持独立的选中图清单。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from core.project_paths import DATA_DIR, MODEL_PATH, TESTA_DIR
from evaluation.metrics import evaluate_group, topk_hits
from features.image_features import list_images
from preprocessing.prepare_candidates import load_preferences, preferred_candidate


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

    val_dir = TESTA_DIR if data_dir.resolve() == DATA_DIR.resolve() else data_dir / "val_groups"

    groups = []
    for group_id in val_groups:
        group_dir = val_dir / group_id
        names = list_images(str(group_dir))
        preferred = preferred_candidate(group_id, names, preferences)
        groups.append((group_dir, preferred))

    print(f"评测模型：{model_path.resolve()}")
    if model_path.resolve() == MODEL_PATH and data_dir.resolve() == DATA_DIR.resolve():
        print("仓库自带的5组已参与双视角模型训练，本次结果仅供自检。")
    print(f"验证组：{val_groups}")
    ranks = [evaluate_group(group, preferred, model_path, prepared)[1] for group, preferred in groups]
    hits = topk_hits(ranks)
    total = len(ranks)
    print(f"有效组数：{total}")
    print(f"Top-1准确率：{hits[1]}/{total}（{hits[1] / total:.2%}）")
    print(f"Top-3命中率：{hits[3]}/{total}（{hits[3] / total:.2%}）")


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
