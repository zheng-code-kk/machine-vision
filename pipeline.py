# pipeline.py
import os
import glob
from pathlib import Path
import pandas as pd

# 1. 导入 A 和 B 的模块 (按照 A 提供的接口)
from scene_classifier import ClipSceneClassifier
from features import extract_folder
from project_paths import MODEL_PATH
from ranker import load_model, predict_scores

def run_pipeline(group_folder_path: str, model_path: str | Path = MODEL_PATH):
    # 获取所有图片路径
    image_paths = sorted(glob.glob(os.path.join(group_folder_path, "*.png")) + 
                         glob.glob(os.path.join(group_folder_path, "*.jpg")))
    if not image_paths:
        return {"error": "文件夹中没有图片"}
    if not Path(model_path).is_file():
        return {"error": f"找不到排序模型：{model_path}。请先运行train.py。"}

    # 2. 自动识别场景 (调用 A 的代码)
    clf = ClipSceneClassifier()
    scene_names = ["人像", "风景", "建筑", "街拍", "弱光"]
    # 计算组级别软标签：对每张图的概率求平均
    probs = clf.image_probs(image_paths).mean(axis=0)
    scene_dict = dict(zip(scene_names, probs))
    
    # 找出概率最高的那个场景，用于界面展示和生成理由
    top_scene = max(scene_dict, key=scene_dict.get)

    # 3. 提取特征 (调用 B 的代码)
    feats = extract_folder(group_folder_path) 
    # 注意：A 的代码用的是 group_dir，B 的代码应该处理了读取该文件夹下所有图片
    # 这里 feats 应该是一个 DataFrame 或者能够对应到每张图的结构

    # 4. 打分排序 (调用 A 的代码)
    model = load_model(model_path)
    scores = predict_scores(feats, scene_dict, model=model) # 传入软标签字典

    # ---- 下面的逻辑根据 feats 和 scores 的结构进行适配 ----
    # 假设 scores 是一个和图片数量对应的列表
    # 如果你的 feats 是 DataFrame，且行顺序和 image_paths 一致：
    
    # 为了排序，我们建个临时列表
    results = []
    # 注意：这里需要确保 scores 和 image_paths 一一对应。
    # 如果 B 的 extract_folder 返回的表里自带图片路径，最好直接用表里的。
    for idx, img_path in enumerate(image_paths):
        results.append({
            "image_path": img_path,
            "score": scores[idx] # 假设顺序一致
        })
        
    # 按分数降序排列
    results.sort(key=lambda x: x["score"], reverse=True)
    
    best_image = results[0]["image_path"]
    top3_images = [res["image_path"] for res in results[:3]]

    # 5. 生成理由 (调用你自己写的 explanation.py)
    from explanation import generate_explanation
    # 注意：这里把 top_scene 传进去，以及排序后的结果
    explanation = generate_explanation(top_scene, results, best_image)

    return {
        "scene": top_scene,
        "scene_probs": scene_dict, # 保留软标签，给报告用
        "best_image": best_image,
        "top3": top3_images,
        "explanation": explanation,
        "raw_scores": results
    }
