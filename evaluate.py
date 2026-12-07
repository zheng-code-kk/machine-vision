# evaluate.py
import os
import glob
from pipeline import run_pipeline

def evaluate_val_set(val_dir="./data/val_groups"):
    """
    遍历验证集文件夹，计算 Top-1 准确率和 Top-3 命中率
    """
    group_folders = [f for f in glob.glob(os.path.join(val_dir, "*")) if os.path.isdir(f)]
    
    total_groups = 0
    top1_correct = 0
    top3_correct = 0
    
    for group_path in group_folders:
        total_groups += 1
        result = run_pipeline(group_path)
        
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
    evaluate_val_set()