# evaluate.py
import argparse
import os
import glob
from pathlib import Path

from pipeline import run_pipeline
from project_paths import MODEL_PATH, VAL_GROUPS_DIR

def evaluate_val_set(val_dir: str | Path = VAL_GROUPS_DIR, model_path: str | Path = MODEL_PATH):
    """
    遍历验证集文件夹，计算 Top-1 准确率和 Top-3 命中率
    """
    group_folders = sorted(f for f in glob.glob(os.path.join(val_dir, "*")) if os.path.isdir(f))
    if not group_folders:
        raise ValueError(f"验证目录没有图片组：{val_dir}。请先运行run_b.py或指定--val-dir。")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"找不到排序模型：{model_path}。请先运行train.py或指定--model。")
    
    total_groups = 0
    top1_correct = 0
    top3_correct = 0
    
    for group_path in group_folders:
        total_groups += 1
        result = run_pipeline(group_path, model_path=model_path)
        
        if "error" in result:
            print(f"跑挂了: {group_path}")
            continue
            
        best_image = result["best_image"]
        top3 = result["top3"]
        
        # 找真值 GT.jpg (假设你发我的图都是这个名字)
        gt_path = os.path.join(group_path, "GT.jpg")
        if not os.path.exists(gt_path):
            # 兼容有些图可能是 .png 格式
            gt_path = os.path.join(group_path, "GT.png")
            
        # 评测逻辑
        if os.path.abspath(best_image) == os.path.abspath(gt_path):
            top1_correct += 1
            
        if any(os.path.abspath(img) == os.path.abspath(gt_path) for img in top3):
            top3_correct += 1
            
    print(f"=== 验证集评测结果 ===")
    print(f"总组数: {total_groups}")
    print(f"Top-1 准确率: {top1_correct / total_groups * 100:.2f}%")
    print(f"Top-3 命中率: {top3_correct / total_groups * 100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评测验证集的Top-1准确率和Top-3命中率")
    parser.add_argument("--val-dir", type=Path, default=VAL_GROUPS_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    try:
        evaluate_val_set(args.val_dir, args.model)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
