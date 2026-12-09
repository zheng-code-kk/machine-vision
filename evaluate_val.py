# evaluate_val.py
import os
import glob
import sys
import pandas as pd
from pathlib import Path

from pipeline import run_pipeline
from project_paths import MODEL_PATH

def evaluate_5_groups():
    # 寻找划分清单
    manifest_path = Path("data/split_manifest.csv")
    if not manifest_path.exists():
        print("找不到 data/split_manifest.csv，请先运行 B 的 split_dataset.py")
        return

    manifest = pd.read_csv(manifest_path)
    val_groups = manifest[manifest["split"] == "val"]["group_id"].tolist()

    if not val_groups:
        print("在 split_manifest.csv 中没有找到 split 为 val 的组。")
        return

    # 确认这 5 组图片所在的文件夹（B 可能在 data/val_groups 或者根目录的 val_groups）
    # 这里我们假设 B 建了 data/val_groups
    val_dir = Path("data/val_groups")
    if not val_dir.exists():
        # 兜底，如果直接放在根目录
        val_dir = Path("val_groups")
        if not val_dir.exists():
            print(f"找不到验证集文件夹：{val_dir}。请确认图片位置。")
            return

    total_groups = 0
    top1_correct = 0
    top3_correct = 0

    print(f"=== 开始评测 5 组内部验证集 ===")
    print(f"验证组: {val_groups}")

    for group_id in val_groups:
        group_path = str(val_dir / group_id)
        if not os.path.exists(group_path):
            print(f"找不到文件夹: {group_path}")
            continue

        total_groups += 1
        result = run_pipeline(group_path, model_path=MODEL_PATH)
        
        if "error" in result:
            print(f"跑挂了: {group_path}")
            continue
            
        best_image = result["best_image"]
        top3 = result["top3"]
        
        gt_path = os.path.join(group_path, "GT.jpg")
        if not os.path.exists(gt_path):
            gt_path = os.path.join(group_path, "GT.png")
            
        if os.path.abspath(best_image) == os.path.abspath(gt_path):
            top1_correct += 1
            
        if any(os.path.abspath(img) == os.path.abspath(gt_path) for img in top3):
            top3_correct += 1
            
    print(f"\n=== 5组验证集评测结果 ===")
    print(f"有效组数: {total_groups}")
    if total_groups > 0:
        print(f"Top-1 准确率: {top1_correct / total_groups * 100:.2f}%")
        print(f"Top-3 命中率: {top3_correct / total_groups * 100:.2f}%")

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    evaluate_5_groups()
