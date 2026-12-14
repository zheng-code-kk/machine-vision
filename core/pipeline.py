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
    """解释首选与第二名的加权分差。CLIP偏好不能证明表情、对焦或遮挡情况。"""
    if len(results) == 1:
        return "本组只有一张照片，没有其他候选可比较。"
    first, second = results[:2]
    margin = first["score"] - second["score"]
    if margin == 0:
        return "前两张综合得分相同，建议对照原图再选。"

    labels = {
        "center": "中心裁剪评分",
        "full_frame": "完整画幅评分",
        "sharpness": "全图清晰度",
        "penalty": "拖影和倾斜扣分",
    }
    gaps = {key: value - second["contributions"][key]
            for key, value in first["contributions"].items()}
    lead = max(gaps, key=gaps.get)
    other = second.get("image_name", "")
    if margin < 0.005 or gaps[lead] < 0.005:
        return f"与第二名{other}的综合分差只有{margin:.4g}分，两张非常接近，建议对照原图再选。"

    summary = f"综合分比第二名{other}高{margin:.2f}分。"
    if lead == "penalty":
        main = f"主要原因是拖影和倾斜合计少扣了{gaps[lead]:.2f}分。"
    else:
        main = f"主要优势是{labels[lead]}，这一项加权后领先{gaps[lead]:.2f}分。"

    # 画面中央和完整画幅都领先时，说明清晰度在这次选择中起了什么作用。
    if (lead in ("center", "full_frame") and min(gaps.get("center", 0), gaps.get("full_frame", 0)) >= 0.005
            and "sharpness" in gaps and abs(gaps.get("penalty", 0)) < 0.005):
        if gaps["sharpness"] <= -0.01:
            detail = "虽然第二名的全图清晰度更高，但首选在中心裁剪和完整画幅两项上的优势抵消了这部分差距。"
        elif abs(gaps["sharpness"]) < 0.01:
            detail = "两张的全图清晰度接近，首选在中心裁剪和完整画幅两项上的得分都更高。"
        else:
            detail = "另一个视角的评分和全图清晰度也都高于第二名。"
        return summary + "\n" + main + detail

    rest = {key: gap for key, gap in gaps.items() if key != lead and abs(gap) >= 0.005}
    if not rest:
        return summary + "\n" + main + "其他项目的分差都很小。"
    key = min(rest, key=rest.get) if min(rest.values()) < 0 else max(rest, key=rest.get)
    delta = rest[key]
    if key == "penalty":
        change = "少扣" if delta > 0 else "多扣"
        detail = f"拖影和倾斜合计{change}了{abs(delta):.2f}分。"
    elif delta < 0:
        detail = f"第二名的{labels[key]}高出{abs(delta):.2f}分，但综合分仍较低。"
    else:
        detail = f"{labels[key]}也领先{delta:.2f}分。"
    return summary + "\n" + main + detail


def add_explanation(result, model_name=LLAVA_MODEL, *, local_only=True):
    """只把首选照片和评分依据传给LLaVA，保留原排序。"""
    info = explain_selection(result["best_image"], result.get("ranking_evidence", "综合得分最高"),
                             model_name, local_only=local_only)
    if info["status"] == "generated":
        extra = "画面细节：" + info["reason"]
    else:
        extra = f"仅展示评分依据（{info['error']}）。"
    return {**result, "llava": info, "explanation": result["explanation"] + "\n" + extra}


def run_pipeline(group_folder_path: str, model_path: str | Path = MODEL_PATH, *,
                 prepared: bool = False, llava_model: str | Path | None = None,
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
