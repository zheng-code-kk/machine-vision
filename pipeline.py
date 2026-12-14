# pipeline.py
import os
from pathlib import Path

import numpy as np
import pandas as pd

# 1. 导入模块
from scene_classifier import UNKNOWN_SCENE, get_classifier
from features import attach_scores, ensure_same_images, extract_folder, list_images, rank_table
from project_paths import MODEL_PATH
from ranker import CLIP_RANKING_INPUTS, DUAL_VIEW_INPUTS, SCENES, SceneConditionalRanker, predict_scores
from explanation import generate_explanation
from llava_explainer import LLAVA_MODEL, explain_selection

# 全局缓存模型，避免每次跑一组图都要重新加载大模型
_MODEL_CACHE = {}

def get_ranker(model_path: str | Path = MODEL_PATH):
    model_path = Path(model_path).resolve()
    if model_path not in _MODEL_CACHE:
        print(f"正在加载排序模型：{model_path}...")
        _MODEL_CACHE[model_path] = SceneConditionalRanker.load(model_path)
    return _MODEL_CACHE[model_path]


def get_models(model_path: str | Path = MODEL_PATH, *, need_scene=True):
    model = get_ranker(model_path)
    need_encoder = getattr(model, "ranking_input", None) in CLIP_RANKING_INPUTS
    return (get_classifier() if need_scene or need_encoder else None), model


def _override_probs(scene):
    if not scene:
        return []
    if set(scene) - set(SCENES):
        raise ValueError("场景标签包含未知类别")
    values = np.array([scene.get(s, 0) for s in SCENES], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("场景概率无效")
    return values / values.sum()


def _ranking_evidence(results):
    """按实际加权分差解释首选相对第二名的优势，含触发后的扣分。"""
    if len(results) == 1:
        return "本组只有一张照片。"
    first, second = results[:2]
    if first["score"] == second["score"]:
        return "前两张综合得分相同。"
    labels = {"center": "中心裁剪的CLIP选片分", "full_frame": "完整画幅的CLIP选片分",
              "sharpness": "全图清晰度", "penalty": "拖影和倾斜扣分较少"}
    gap = {k: v - second["contributions"][k] for k, v in first["contributions"].items()}
    key = max(gap, key=gap.get)
    return f"与第二名相比，得分优势主要来自{labels[key]}。"


def add_explanation(result, model_name=LLAVA_MODEL, *, local_only=True):
    """只添加解释字段，生成器看不到候选列表或可修改的排序对象。"""
    info = explain_selection(result["best_image"], result.get("ranking_evidence", "综合得分最高"),
                             model_name, local_only=local_only)
    if info["status"] == "generated":
        extra = "LLaVA画面解读：" + info["reason"]
    else:
        extra = f"仅展示评分依据（{info['error']}）。"
    return {**result, "llava": info, "explanation": result["explanation"] + "\n" + extra}


def run_pipeline(group_folder_path: str, model_path: str | Path = MODEL_PATH, *,
                 prepared: bool = False, llava_model: str | Path | None = LLAVA_MODEL,
                 local_only: bool = True, scene_override: dict[str, float] | None = None):
    """scene_override为None时自动识别，空字典关闭场景融合，其他字典指定场景分布。"""
    # CLIP 和特征表使用相同的候选图片规则，兼容大小写与 .jpeg。
    if not Path(group_folder_path).is_dir():
        return {"error": "文件夹中没有图片"}
    image_names = list_images(group_folder_path)
    image_paths = [os.path.join(group_folder_path, name) for name in image_names]
    if not image_paths:
        return {"error": "文件夹中没有图片"}
    if not Path(model_path).is_file():
        return {"error": f"找不到排序模型：{model_path}。请拉取仓库权重或用--model指定已有模型。"}

    # 获取全局模型
    clf, model = get_models(model_path, need_scene=scene_override is None)
    probs = None if scene_override is None else _override_probs(scene_override)

    ranking_input = getattr(model, "ranking_input", None)
    use_clip = ranking_input in CLIP_RANKING_INPUTS
    penalty_flags = {}
    details = {}
    if use_clip:
        from clip_ranker import encode_candidates, group_scene_probs, load_candidate_image, score_images

        images = [load_candidate_image(path, prepared=prepared) for path in image_paths]
        dual_view = ranking_input in DUAL_VIEW_INPUTS
        embeddings = encode_candidates(clf, images, full_frame=getattr(model, "full_frame", False),
                                       dual_view=dual_view)
        if probs is None:
            probs = (group_scene_probs(clf, embeddings) if dual_view else
                     clf.probabilities_from_embeddings(embeddings).mean(axis=0))
        scores, subject_used, completeness = score_images(
            images, embeddings.cpu().numpy(), model, ranking_input=ranking_input, penalty_flags=penalty_flags,
            scene_probs=probs, score_details=details,
        )
        feats = pd.DataFrame({"image_name": image_names, **penalty_flags})
        if completeness is not None:
            feats["subject_completeness"] = completeness
            feats["subject_sharpness_used"] = subject_used
    else:
        if probs is None:
            probs = clf.image_probs(image_paths).mean(axis=0)
        feats = extract_folder(group_folder_path)
        ensure_same_images(feats.get("image_name", []), image_names)
        scores = predict_scores(feats, dict(zip(SCENES, probs)) or None, model=model)

    scene_dict = dict(zip(SCENES, map(float, probs)))
    if details:
        feats["contributions"] = [dict(zip(details["contributions"], map(float, values)))
                                  for values in zip(*details["contributions"].values())]
    top_scene = max(scene_dict, key=scene_dict.get, default=UNKNOWN_SCENE)
    ranked = rank_table(attach_scores(feats, scores))
    results = []
    for row in ranked.itertuples(index=False):
        item = {
            "image_path": os.path.join(group_folder_path, row.image_name),
            "image_name": row.image_name,
            "score": float(row.score),
        }
        if details:
            item["contributions"] = row.contributions
        if hasattr(row, "subject_completeness"):
            item["subject_sharpness_used"] = bool(row.subject_sharpness_used)
            if np.isfinite(row.subject_completeness):
                item["subject_completeness"] = float(row.subject_completeness)
        item.update({name: bool(getattr(row, name)) for name in penalty_flags})
        results.append(item)

    # 获取最高分图片和前三名
    best_image_path = results[0]["image_path"]
    top3_images = [res["image_path"] for res in results[:3]]

    if ranking_input in DUAL_VIEW_INPUTS:
        evidence = _ranking_evidence(results)
        explanation = f"推荐保留{results[0]['image_name']}。{evidence}"
    elif ranking_input == "clip_motion_tilt":
        explanation = (f"推荐保留{results[0]['image_name']}。"
                       "排序以CLIP选片分和全图清晰度为主，主体拖影和画面倾斜各自有可靠依据时才扣分。")
    elif use_clip:
        from experiments.ablations import describe
        explanation = f"推荐保留{results[0]['image_name']}。" + describe(ranking_input, results[0])
    else:
        explanation = generate_explanation(top_scene, results, best_image_path, feats_df=feats)

    result = {
        "scene": top_scene,
        "scene_probs": scene_dict,
        "best_image": best_image_path,
        "top3": top3_images,
        "explanation": explanation,
        "raw_scores": results
    }
    if details:
        result.update(view_weights=details["weights"], ranking_evidence=evidence)
    if llava_model is not None:
        return add_explanation(result, llava_model, local_only=local_only)
    return result
