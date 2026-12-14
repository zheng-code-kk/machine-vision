"""训练并运行冻结CLIP的候选排序。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from core.ranker import (
    CLIP_RANKING_INPUTS,
    DUAL_VIEW_INPUTS,
    EXPERIMENT_INPUTS,
    SCENES,
    SceneConditionalRanker,
)
from core.scene_classifier import get_classifier
from features.image_features import _gray, _laplacian, list_images, rank_table
from features.image_tilt import tilt_penalty
from features.subject_features import subject_motion_blur
from preprocessing.make_pairs import build_pairs
from preprocessing.prepare_candidates import (
    load_preferences,
    preferred_candidate,
    resize_testa_image,
    save_candidate_jpeg,
)
from preprocessing.split_dataset import visible_group_dirs

# 顺序为中心裁剪、完整画幅、全图清晰度。两种场景识别器共用同一张表。
FIXED_WEIGHTS = (0.55, 0.25, 0.20)
PRESETS = {
    "人像": (0.60, 0.15, 0.25),
    "水面": (0.45, 0.35, 0.20),
    "建筑": (0.45, 0.35, 0.20),
    "物体": (0.55, 0.20, 0.25),
    "森林": (0.50, 0.35, 0.15),
}


def adaptive_weights(probs, presets=PRESETS):
    probabilities = np.asarray(probs, dtype=float)
    if (probabilities.shape != (len(SCENES),) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1.0)):
        raise ValueError("无效的场景概率")
    return tuple((probabilities / probabilities.sum()) @ np.array([presets[s] for s in SCENES]))


def group_scene_probs(classifier, embeddings):
    """用中心视角逐图分类，同一拍摄组共享一套融合权重。"""
    center = classifier.torch.as_tensor(embeddings[:, 0, :], device=classifier.device)
    return classifier.probabilities_from_embeddings(center).mean(axis=0)


def load_candidate_image(path, *, prepared):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    if prepared:
        return rgb
    with BytesIO() as buffer:
        save_candidate_jpeg(resize_testa_image(rgb), buffer)
        buffer.seek(0)
        with Image.open(buffer) as image:
            return image.convert("RGB")


def encode_candidates(classifier, images, *, full_frame=False, dual_view=False):
    """只给CLIP输入补边，清晰度和倾斜等指标始终使用原画幅。"""
    if full_frame or dual_view:
        processor = (classifier.pil_processor if dual_view else classifier.processor).image_processor
        size = processor.crop_size
        target = (size["width"], size["height"])
        padding = tuple(round(value * 255) for value in processor.image_mean)
        padded = [ImageOps.pad(image, target, method=Image.Resampling.BICUBIC, color=padding)
                  for image in images]
        if dual_view:
            center = classifier.encode_images(images, processor=classifier.pil_processor)
            full = classifier.encode_images(padded, processor=classifier.pil_processor)
            return classifier.torch.stack((center, full), dim=1)
        images = padded
    return classifier.encode_images(images)


def _standardize(scores, minimum_std=0.0):
    return (scores - scores.mean()) / max(scores.std(), minimum_std, 1e-8)


def _full_image_sharpness(image):
    gray = _gray(np.asarray(image, dtype=np.float32) / 255.0)
    return float(np.log10(1.0 + _laplacian(gray * 255.0).var()))


def apply_penalties(scores, strengths, penalty_flags, contributions=None):
    if penalty_flags is not None:
        penalty_flags.update({name: values > 0 for name, values in strengths.items()})
    penalty = np.minimum(1.0, sum(strengths.values()))
    used = penalty > 0
    if used.any():
        scores = 0.95 * scores - 0.05 * penalty
        if contributions is not None:
            for values in contributions.values():
                values *= 0.95
            contributions["penalty"] = -0.05 * penalty
    return scores, used


def score_images(images, embeddings, model, *, ranking_input=None, penalty_flags=None,
                 scene_probs=None, score_details=None):
    mode = ranking_input or model.ranking_input
    if mode not in CLIP_RANKING_INPUTS:
        raise ValueError(f"不支持的CLIP排序方式：{mode}")
    dual = mode in DUAL_VIEW_INPUTS
    center = model.predict_scores(embeddings[:, 0, :] if dual else embeddings, None)
    if mode in EXPERIMENT_INPUTS:
        from experiments.ablations import score_ablation
        return score_ablation(images, center, mode, penalty_flags)

    sharpness = np.asarray([_full_image_sharpness(image) for image in images])
    floors = getattr(model, "two_candidate_score_floors", None) if len(images) == 2 else None
    center_floor, sharpness_floor = floors or (0.0, 0.0)
    center_z = _standardize(center, center_floor)
    sharpness_z = _standardize(sharpness, sharpness_floor)
    contributions = None
    if dual:
        if mode == "clip_scene_adaptive":
            if scene_probs is None:
                scene_probs = group_scene_probs(get_classifier(), embeddings)
            # 空场景表示显式关闭自适应，复用相同排序头做固定比例对照。
            weights = FIXED_WEIGHTS if len(scene_probs) == 0 else adaptive_weights(scene_probs, model.scene_presets)
        else:
            weights = model.view_weights
        full_model = model.full_frame_ranker
        full = full_model.predict_scores(embeddings[:, 1, :], None)
        full_floor = getattr(full_model, "two_candidate_score_floors", (0., 0.))[0] if len(images) == 2 else 0.
        contributions = {
            "center": weights[0] * center_z,
            "full_frame": weights[1] * _standardize(full, full_floor),
            "sharpness": weights[2] * sharpness_z,
        }
        scores = sum(contributions.values())
        if score_details is not None:
            score_details.update(weights=dict(zip(contributions, map(float, weights))), contributions=contributions)
    else:
        weight = getattr(model, "clip_weight", 0.5)
        scores = weight * center_z + (1 - weight) * sharpness_z

    strengths = {
        "motion_blur_penalized": np.asarray([subject_motion_blur(image) or 0.0 for image in images]),
        "tilt_penalized": np.asarray([tilt_penalty(image) for image in images]),
    }
    scores, used = apply_penalties(scores, strengths, penalty_flags, contributions)
    return scores, used, None


def _fit_clip_ranker(embeddings, win, lose):
    model = SceneConditionalRanker(l2=1.0, lr=0.05, epochs=200, seed=42)
    model.fit(embeddings, None, win, lose)
    return model


def _calibrate_two_candidate_scores(model, groups):
    """用训练集双候选组的组内标准差中位数设置两项分数下限。"""
    two_candidate_groups = [group for group in groups if len(group.names) == 2]
    if two_candidate_groups:
        clip_stds = [model.predict_scores(group.embeddings, None).std() for group in two_candidate_groups]
        sharpness_stds = [
            np.std([_full_image_sharpness(image) for image in group.images])
            for group in two_candidate_groups
        ]
        model.two_candidate_score_floors = (float(np.median(clip_stds)), float(np.median(sharpness_stds)))


def _save_clip_ranker(model, out_model, *, ranking_input, clip_weight=0.5, full_frame=False):
    model.ranking_input = ranking_input
    if ranking_input not in DUAL_VIEW_INPUTS:
        model.clip_weight = clip_weight
        model.full_frame = full_frame
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_model)
    floors = getattr(model, "two_candidate_score_floors", None)
    if floors is not None:
        clip_floor, sharpness_floor = floors
        print(f"双候选组标准差下限为CLIP={clip_floor:.6g}、全图清晰度={sharpness_floor:.6g}")
    print(f"CLIP候选排序模型：{out_model}")


def train_clip_ranker(data_dir, out_model, *, ranking_input="clip_scene_adaptive", clip_weight=0.5, full_frame=False):
    manifest = pd.read_csv(data_dir / "split_manifest.csv", dtype=str, keep_default_na=False)
    if manifest.group_id.duplicated().any():
        raise ValueError("划分清单包含重复组。")
    groups = manifest.loc[manifest.split == "train", "group_id"]
    candidates = {group: list_images(str(data_dir / "train_groups" / group)) for group in groups}
    if not candidates or any(len(names) < 2 for names in candidates.values()):
        raise ValueError("训练清单应至少包含一个训练组，每组至少有两张候选。")
    preferences = load_preferences(data_dir / "prepared" / "preferences.csv")
    winners = {group: preferred_candidate(group, names, preferences) for group, names in candidates.items()}
    feats = pd.DataFrame(((group, name) for group, names in candidates.items() for name in names),
                         columns=["group_id", "image_name"])
    pairs = pd.read_csv(data_dir / "train_pairs.csv", dtype=str, keep_default_na=False)
    if set(pairs.group_id) != set(groups) or (pairs.winner == pairs.loser).any():
        raise ValueError("偏好对须覆盖划分清单中的全部训练组，且两端是不同的候选。")
    if not pairs.winner.eq(pairs.group_id.map(winners)).all():
        raise ValueError("偏好对的胜者必须与统一导出的选中图清单一致。")
    win, lose = build_pairs(feats, pairs)
    if len(win) != len(pairs):
        raise ValueError("偏好对中有候选图未找到。")

    classifier = get_classifier()
    training = []
    for group, names in candidates.items():
        images = [load_candidate_image(data_dir / "train_groups" / group / name, prepared=True) for name in names]
        encoded = encode_candidates(classifier, images, full_frame=full_frame,
                                    dual_view=ranking_input in DUAL_VIEW_INPUTS).cpu().numpy()
        training.append(CandidateGroup(group, names, winners[group], images, encoded))
    model = _fit_views(training, win, lose, ranking_input)
    print(f"训练集：{len(groups)}组，{len(feats)}张图，{len(win)}条偏好对")
    _save_clip_ranker(model, out_model, ranking_input=ranking_input, clip_weight=clip_weight, full_frame=full_frame)


@dataclass
class CandidateGroup:
    group_id: str
    names: list[str]
    preferred: str
    images: list[Image.Image]
    embeddings: np.ndarray


def _load_prepared_groups(prepared_dir, *, full_frame=False, dual_view=False):
    folders = visible_group_dirs(prepared_dir / "groups")
    preferences = load_preferences(prepared_dir / "preferences.csv")
    if set(preferences) != {folder.name for folder in folders} or len(folders) < 2:
        raise ValueError("交叉验证至少需要两个拍摄组，且选中图清单须覆盖所有组。")

    candidates = []
    for folder in folders:
        names = list_images(str(folder))
        preferred = preferred_candidate(folder.name, names, preferences)
        if len(names) < 2:
            raise ValueError(f"{folder.name}至少需要两张候选图。")
        candidates.append((folder, names, preferred))

    classifier = get_classifier()
    groups = []
    for folder, names, preferred in candidates:
        images = [load_candidate_image(folder / name, prepared=True) for name in names]
        embeddings = encode_candidates(classifier, images, full_frame=full_frame, dual_view=dual_view).cpu().numpy()
        groups.append(CandidateGroup(folder.name, names, preferred, images, embeddings))
    return groups


def _fit_views(groups, win, lose, ranking_input):
    if ranking_input in DUAL_VIEW_INPUTS:
        # 两个排序头共享同一折的偏好对，各自拟合特征标准化和双候选分数下限。
        center = [replace(group, embeddings=group.embeddings[:, 0, :]) for group in groups]
        full = [replace(group, embeddings=group.embeddings[:, 1, :]) for group in groups]
        model = _fit_views(center, win, lose, "clip_motion_tilt")
        model.full_frame_ranker = _fit_views(full, win, lose, "clip_motion_tilt")
        if ranking_input == "clip_scene_adaptive":
            model.scene_presets = PRESETS.copy()
        else:
            model.view_weights = FIXED_WEIGHTS
        return model
    model = _fit_clip_ranker(np.vstack([group.embeddings for group in groups]), win, lose)
    if ranking_input == "clip_motion_tilt":
        _calibrate_two_candidate_scores(model, groups)
    return model


def _fit_preference_groups(groups, *, ranking_input="clip_scene_adaptive"):
    win, lose = [], []
    offset = 0
    for group in groups:
        winner = group.names.index(group.preferred)
        for index in range(len(group.names)):
            if index != winner:
                win.append(offset + winner)
                lose.append(offset + index)
        offset += len(group.names)
    return _fit_views(groups, win, lose, ranking_input)


def cross_validate_groups(groups, *, ranking_input="clip_scene_adaptive", clip_weight=0.5):
    """留出整组，给每组生成一次仅由其余拍摄组训练后的排名。"""
    results = []
    for held_out in groups:
        training = [group for group in groups if group.group_id != held_out.group_id]
        model = _fit_preference_groups(training, ranking_input=ranking_input)
        if ranking_input == "clip_motion_tilt":
            model.clip_weight = clip_weight
        penalty_flags = {}
        scores, _, _ = score_images(held_out.images, held_out.embeddings, model,
                                       ranking_input=ranking_input, penalty_flags=penalty_flags)
        ranked = rank_table(pd.DataFrame({"image_name": held_out.names, "score": scores}))
        preferred_rank = ranked.loc[ranked.image_name.eq(held_out.preferred), "rank"].iloc[0]
        row = {
            "group_id": held_out.group_id,
            "n_images": len(held_out.names),
            "predicted_image": ranked.iloc[0]["image_name"],
            "preferred_image": held_out.preferred,
            "preferred_rank": int(preferred_rank),
            "training_groups": len(training),
            "training_pairs": sum(len(group.names) - 1 for group in training),
        }
        for name, flags in penalty_flags.items():
            column = {"subject_composition_used": "composition_scored_images",
                      "edge_clutter_penalized": "edge_penalized_images"}.get(name, f"{name}_images")
            row[column] = int(flags.sum())
        results.append(row)
    return pd.DataFrame(results)


def cross_validate_and_train(data_dir, out_model, cv_results, *, ranking_input="clip_scene_adaptive",
                             clip_weight=0.5, full_frame=False):
    groups = _load_prepared_groups(data_dir / "prepared", full_frame=full_frame,
                                   dual_view=ranking_input in DUAL_VIEW_INPUTS)
    results = cross_validate_groups(groups, ranking_input=ranking_input, clip_weight=clip_weight)
    cv_results.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(cv_results, index=False, encoding="utf-8-sig")
    total = len(results)
    for k in (1, 3):
        hits = results.preferred_rank.le(k).sum()
        print(f"留一组交叉验证Top-{k}：{hits}/{total}（{hits / total:.2%}）")
    print(f"选中图平均名次：{results.preferred_rank.mean():.2f}")
    print(f"交叉验证明细：{cv_results}")

    model = _fit_preference_groups(groups, ranking_input=ranking_input)
    print(f"最终训练：{len(groups)}组，{sum(len(group.names) - 1 for group in groups)}条偏好对")
    _save_clip_ranker(model, out_model, ranking_input=ranking_input, clip_weight=clip_weight, full_frame=full_frame)


def main(*, experiment_options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="统一导出的训练数据目录")
    parser.add_argument("--out-model", type=Path, help="候选模型保存路径")
    parser.add_argument("--cross-validate", action="store_true", help="对prepared中的全部拍摄组做留一组交叉验证并重训")
    parser.add_argument("--cv-results", type=Path, help="留一组交叉验证明细CSV路径")
    parser.add_argument("--clip-weight", type=float, default=0.5,
                        help="配合--motion-tilt指定CLIP占比，余下为全图清晰度")
    parser.add_argument("--full-frame", action="store_true", help="CLIP输入等比缩放并补边，保留完整画幅")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scene-adaptive", dest="ranking_input", action="store_const", const="clip_scene_adaptive",
                      help="按每组CLIP场景概率融合双视角与清晰度，沿用拖影和倾斜扣分")
    mode.add_argument("--dual-view", dest="ranking_input", action="store_const", const="clip_dual_view",
                      help="中心裁剪CLIP、完整画幅CLIP和全图清晰度按55/25/20融合，沿用拖影和倾斜扣分")
    mode.add_argument("--motion-tilt", dest="ranking_input", action="store_const", const="clip_motion_tilt",
                      help="分别检查主体拖影和画面倾斜，两项合计最多扣5%%")
    if experiment_options:
        experiment_options(mode)
    parser.set_defaults(ranking_input="clip" if experiment_options else "clip_scene_adaptive")
    args = parser.parse_args()
    ranking_input = args.ranking_input
    if args.full_frame and ranking_input in DUAL_VIEW_INPUTS:
        parser.error("双视角模型已包含完整画幅，不能同时指定--full-frame")
    if not 0 <= args.clip_weight <= 1:
        parser.error("--clip-weight必须在0和1之间")
    if args.clip_weight != 0.5 and ranking_input != "clip_motion_tilt":
        parser.error("自定义--clip-weight须配合--motion-tilt使用")
    options = dict(ranking_input=ranking_input, clip_weight=args.clip_weight, full_frame=args.full_frame)
    model_name = "subject" if ranking_input == "clip" else ranking_input.removeprefix("clip_")
    suffix = ""
    if args.clip_weight != 0.5:
        suffix += f"_w{args.clip_weight:g}"
    if args.full_frame:
        suffix += "_full_frame"
    model_name += suffix
    try:
        if args.cross_validate:
            out_model = args.out_model or args.data_dir / f"{model_name}_all_groups.pkl"
            cv_name = "leave_one_group_out.csv" if ranking_input == "clip" else f"leave_one_group_out_{ranking_input}.csv"
            cv_results = args.cv_results or args.data_dir / f"{Path(cv_name).stem}{suffix}.csv"
            if out_model.resolve() == cv_results.resolve():
                parser.error("模型和交叉验证明细须使用不同的文件路径。")
            cross_validate_and_train(args.data_dir, out_model, cv_results, **options)
        else:
            if args.cv_results is not None:
                parser.error("--cv-results与--cross-validate配合使用。")
            out_model = args.out_model or args.data_dir / f"{model_name}.pkl"
            train_clip_ranker(args.data_dir, out_model, **options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
