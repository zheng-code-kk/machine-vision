# pipeline.py
import os
import glob
from pathlib import Path
import pandas as pd

# 1. 导入模块
from scene_classifier import ClipSceneClassifier
from features import extract_folder
from project_paths import MODEL_PATH
from ranker import load_model, predict_scores
from explanation import generate_explanation

# 全局缓存模型，避免每次跑一组图都要重新加载大模型
_GLOBAL_CLF = None
_GLOBAL_MODEL = None

def get_models():
    global _GLOBAL_CLF, _GLOBAL_MODEL
    if _GLOBAL_CLF is None:
        print("正在加载 CLIP 模型（全局只加载一次）...")
        _GLOBAL_CLF = ClipSceneClassifier()
    if _GLOBAL_MODEL is None:
        print(f"正在加载排序模型：{MODEL_PATH}...")
        _GLOBAL_MODEL = load_model(MODEL_PATH)
    return _GLOBAL_CLF, _GLOBAL_MODEL

def run_pipeline(group_folder_path: str, model_path: str | Path = MODEL_PATH):
    # 获取所有图片路径
    image_paths = sorted(glob.glob(os.path.join(group_folder_path, "*.png")) + 
                         glob.glob(os.path.join(group_folder_path, "*.jpg")))
    if not image_paths:
        return {"error": "文件夹中没有图片"}
    if not Path(model_path).is_file():
        return {"error": f"找不到排序模型：{model_path}。请先运行train.py。"}

    # 获取全局模型
    clf, model = get_models()

    # 2. 自动识别场景
    scene_names = ["人像", "水面", "建筑", "物体", "森林"]
    # 计算组级别软标签：对每张图的概率求平均
    probs = clf.image_probs(image_paths).mean(axis=0)
    scene_dict = dict(zip(scene_names, probs))
    
    # 找出概率最高的那个场景，用于界面展示和生成理由
    top_scene = max(scene_dict, key=scene_dict.get)

    # 3. 提取特征
    feats = extract_folder(group_folder_path) 

    # 4. 打分排序
    scores = predict_scores(feats, scene_dict, model=model)

    # 为了排序，我们建个临时列表
    results = []
    for idx, img_path in enumerate(image_paths):
        results.append({
            "image_path": img_path,
            "score": float(scores[idx])
        })
        
    # --- 修复：定义缺失的变量 ---
    # 按分数降序排列
    results.sort(key=lambda x: x["score"], reverse=True)
    
    # 获取最高分图片和前三名
    best_image_path = results[0]["image_path"]
    top3_images = [res["image_path"] for res in results[:3]]

    # 5. 生成理由
    # 把 feats 传进去，实现多样化解释
    explanation = generate_explanation(top_scene, results, best_image_path, feats_df=feats)

    return {
        "scene": top_scene,
        "scene_probs": scene_dict,
        "best_image": best_image_path,
        "top3": top3_images,
        "explanation": explanation,
        "raw_scores": results
    }