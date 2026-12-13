# evaluate_testA.py
import argparse
import os
import glob
import sys
from pathlib import Path

from pipeline import run_pipeline
from project_paths import MODEL_PATH, TESTA_DIR

def evaluate_testA(model_path: Path = MODEL_PATH):
    val_dir = TESTA_DIR
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到排序模型：{model_path}")
    if not val_dir.exists():
        print(f"找不到 testA 文件夹：{val_dir.resolve()}。请确认你放在根目录了。")
        return

    group_folders = sorted(f for f in glob.glob(os.path.join(val_dir, "*")) if os.path.isdir(f))
    if not group_folders:
        print("testA 文件夹里没有子文件夹。")
        return
        
    total_groups = 0
    top1_correct = 0
    top3_correct = 0
    
    print(f"评测模型：{model_path}")
    if model_path == MODEL_PATH:
        print("双视角模型已用全部testA训练。以下为训练集自检，留一组交叉验证请运行clip_ranker.py。")

    for group_path in group_folders:
        total_groups += 1
        result = run_pipeline(group_path, model_path=model_path, llava_model=None)
        
        if "error" in result:
            raise ValueError(f"{group_path}评测失败：{result['error']}")
            
        best_image = result["best_image"]
        top3 = result["top3"]
        
        # 兼容 .jpg 和 .png 的 GT
        gt_path = os.path.join(group_path, "GT.jpg")
        if not os.path.exists(gt_path):
            gt_path = os.path.join(group_path, "GT.png")
            
        if os.path.abspath(best_image) == os.path.abspath(gt_path):
            top1_correct += 1
            
        if any(os.path.abspath(img) == os.path.abspath(gt_path) for img in top3):
            top3_correct += 1
            
    print(f"\n=== 测试集 A 最终评测结果 ===")
    print(f"总组数: {total_groups}")
    if total_groups > 0:
        print(f"Top-1 准确率: {top1_correct / total_groups * 100:.2f}%")
        print(f"Top-3 命中率: {top3_correct / total_groups * 100:.2f}%")

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="用指定权重自检testA，默认使用场景自适应双视角CLIP")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="排序模型路径")
    args = parser.parse_args()
    try:
        evaluate_testA(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
