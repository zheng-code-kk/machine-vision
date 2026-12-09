# pipeline.py
"""选片主流程：识别场景 -> 提取特征 -> 打分 -> 排序 -> 生成理由。

修复要点（原来这段有两个坑）：
1. 图片枚举用 glob("*.png") + glob("*.jpg")，漏掉 .JPG/.jpeg 等，
   而特征表由 extract_folder 用另一套规则生成，两边数量不一致；
2. 再把 scores[idx] 按列表下标贴回文件名，于是分数整体错位、程序还不报错。

现在：枚举统一走 features.list_images（大小写无关），分数按行贴回同一张特征表，
对齐前强校验长度与文件集合，不一致直接抛异常。
"""
import os
from pathlib import Path

from features import (attach_scores, ensure_same_images, extract_folder,
                      list_images, rank_table)
from project_paths import MODEL_PATH
from ranker import load_model, predict_scores
from scene_classifier import UNKNOWN_SCENE, get_scene_probs, probs_to_scene


def run_pipeline(group_folder_path: str, model_path: str | Path = MODEL_PATH, method: str = "auto"):
    group_folder_path = str(group_folder_path)

    # 1. 候选图：统一枚举（大小写无关）。GT.jpg 与原有评测口径保持一致，仍参与排序
    image_names = list_images(group_folder_path)
    if not image_names:
        return {"error": "文件夹中没有图片"}
    if not Path(model_path).is_file():
        return {"error": f"找不到排序模型：{model_path}。请先运行train.py。"}
    try:
        model = load_model(model_path)
    except ValueError as exc:
        return {"error": str(exc)}

    # 2. 场景识别：CLIP 单例，整轮只加载一次
    vote_paths = [os.path.join(group_folder_path, f) for f in image_names[:6]]
    probs, used_method = get_scene_probs(vote_paths, method=method)
    scene_dict = probs_to_scene(probs)
    top_scene = max(scene_dict, key=scene_dict.get, default=UNKNOWN_SCENE)

    # 3. 特征：一次遍历出全部图的特征，后面全以这张表为准
    feats = extract_folder(group_folder_path)
    ensure_same_images(feats["image_name"], image_names)

    # 4. 打分：按行贴回同一张表，长度不符会在这里抛错
    feats = attach_scores(feats, predict_scores(feats, scene_dict or None, model=model))
    ranked = rank_table(feats)

    # 5. 结果：图片路径由表里的 image_name 拼出，名字和分数永远同源
    results = [{"image_path": os.path.join(group_folder_path, r["image_name"]),
                "image_name": r["image_name"],
                "score": float(r["score"])} for _, r in ranked.iterrows()]

    from explanation import generate_explanation
    explanation = generate_explanation(top_scene if scene_dict else None, results, results[0]["image_path"])

    return {
        "scene": top_scene,
        "scene_probs": scene_dict,
        "scene_method": used_method,
        "best_image": results[0]["image_path"],
        "top3": [r["image_path"] for r in results[:3]],
        "explanation": explanation,
        "raw_scores": results,
    }
