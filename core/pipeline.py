"""对同组照片打分，返回首选、前三名和选片依据。"""
import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from core.explanation import generate_explanation
from core.llava_explainer import LLAVA_MODEL, explain_selection
from core.project_paths import MODEL_PATH
from core.ranker import CLIP_RANKING_INPUTS, DUAL_VIEW_INPUTS, SCENES, SceneConditionalRanker, predict_scores
from core.scene_classifier import UNKNOWN_SCENE, get_classifier
from features.image_features import attach_scores, ensure_same_images, extract_folder, list_images, rank_table


def get_ranker(model_path: str | Path = MODEL_PATH):
    return _load_ranker(Path(model_path).resolve())


@cache
def _load_ranker(path: Path):
    return SceneConditionalRanker.load(path)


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
    """找出首选与第二名之间加权分差最大的一项。"""
    if len(results) == 1:
        return "本组只有一张照片。"
    first, second = results[:2]
    if first["score"] == second["score"]:
        return "前两张综合得分相同。"
    reasons = {
        "center": "中心裁剪的CLIP评分更高",
        "full_frame": "完整画幅的CLIP评分更高",
        "sharpness": "全图清晰度更高",
        "penalty": "拖影或倾斜扣分更少",
    }
    gap = {k: v - second["contributions"][k] for k, v in first["contributions"].items()}
    key = max(gap, key=gap.get)
    return f"和第二名相比，这张照片的{reasons[key]}。"


def add_explanation(result, model_name=LLAVA_MODEL, *, local_only=True):
    """只把首选照片和评分依据传给LLaVA，保留原排序。"""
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
    image_names = list_images(group_folder_path) if Path(group_folder_path).is_dir() else []
    image_paths = [os.path.join(group_folder_path, name) for name in image_names]
    if not image_paths:
        return {"error": "文件夹中没有图片"}
    if not Path(model_path).is_file():
        return {"error": f"找不到排序模型：{model_path}。请拉取仓库权重或用--model指定已有模型。"}

    clf, model = get_models(model_path, need_scene=scene_override is None)
    probs = None if scene_override is None else _override_probs(scene_override)

    ranking_input = getattr(model, "ranking_input", None)
    use_clip = ranking_input in CLIP_RANKING_INPUTS
    penalty_flags = {}
    details = {}
    if use_clip:
        from core.clip_ranker import encode_candidates, group_scene_probs, load_candidate_image, score_images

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

    best = results[0]
    if use_clip:
        if dual_view:
            evidence = _ranking_evidence(results)
        elif ranking_input == "clip_motion_tilt":
            evidence = "主要依据CLIP评分和全图清晰度排序，检测到明显的主体拖影或画面倾斜时才扣分。"
        else:
            from experiments.ablations import describe
            evidence = describe(ranking_input, best)
        explanation = f"推荐保留{best['image_name']}。{evidence}"
    else:
        explanation = generate_explanation(top_scene, results, best["image_path"], feats_df=feats)

    result = {
        "scene": top_scene,
        "scene_probs": scene_dict,
        "best_image": best["image_path"],
        "top3": [row["image_path"] for row in results[:3]],
        "explanation": explanation,
        "raw_scores": results
    }
    if details:
        result.update(view_weights=details["weights"], ranking_evidence=evidence)
    if llava_model is not None:
        return add_explanation(result, llava_model, local_only=local_only)
    return result
