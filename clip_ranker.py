"""训练并运行冻结CLIP的候选排序。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from features import _gray, _laplacian, list_images, rank_table
from image_tilt import tilt_penalty
from prepare_candidates import load_preferences, preferred_candidate, resize_testa_image, save_candidate_jpeg
from ranker import CLIP_RANKING_INPUTS, SceneConditionalRanker
from scene_classifier import get_classifier
from split_dataset import visible_group_dirs
from subject_features import edge_clutter, subject_framing, subject_motion_blur, subject_quality
from train import build_pairs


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


def _standardize(scores, minimum_std=0.0):
    return (scores - scores.mean()) / max(scores.std(), minimum_std, 1e-8)


def _full_image_sharpness(image):
    gray = _gray(np.asarray(image, dtype=np.float32) / 255.0)
    return float(np.log10(1.0 + _laplacian(gray * 255.0).var()))


def blend_scores(clip, full, subject, completeness):
    """只在有可比较的可靠主体时，分出全图清晰度的10个百分点。"""
    full_score = _standardize(full)
    subject_score = full_score.copy()
    usable = np.isfinite(subject)
    if usable.sum() >= 2 and np.ptp(subject[usable]) > 1e-8:
        values = subject[usable]
        subject_score[usable] = ((values - values.mean()) / max(values.std(), 0.10)).clip(-2, 2)
    else:
        usable[:] = False
    # 完整度使用绝对扣分上限，避免组内微小差异经标准化放大。
    score = (0.475 * _standardize(clip) + 0.375 * full_score + 0.10 * subject_score
             - 0.05 * (1.0 - completeness))
    return score, usable


def blend_composition(base, framing):
    """对可信主体的过小占比和过窄边距分别施加至多2.5%的扣分。"""
    geometry = np.asarray([item if item is not None else (np.nan, np.nan) for item in framing])
    usable = np.isfinite(geometry).all(axis=1)
    if usable.sum() < 2:
        return base, np.zeros_like(usable)

    area, margin = geometry[usable].T
    area_penalty = 1.0 - np.minimum(area / 0.25, 1.0)
    margin_penalty = 1.0 - np.minimum(margin / 0.05, 1.0)
    scores = 0.95 * base
    scores[usable] -= 0.025 * (area_penalty + margin_penalty)
    return scores, usable


def score_images(images, embeddings, model, *, ranking_input="clip", penalty_flags=None):
    clip = model.predict_scores(embeddings, None)
    if ranking_input != "clip" and ranking_input in CLIP_RANKING_INPUTS:
        full = np.asarray([_full_image_sharpness(image) for image in images])
        floors = None
        if ranking_input == "clip_motion_tilt" and len(images) == 2:
            floors = getattr(model, "two_candidate_score_floors", None)
        clip_floor, sharpness_floor = floors if floors is not None else (0.0, 0.0)
        scores = 0.50 * _standardize(clip, clip_floor) + 0.50 * _standardize(full, sharpness_floor)
        used = np.zeros(len(images), dtype=bool)
        if ranking_input == "clip_composition":
            scores, used = blend_composition(scores, [subject_framing(image) for image in images])
        elif ranking_input == "clip_edge_clutter":
            clutter = np.asarray([edge_clutter(image) for image in images])
            scores, used = 0.95 * scores - 0.05 * clutter, clutter > 0
        elif ranking_input in ("clip_motion_blur", "clip_tilt", "clip_motion_tilt"):
            strengths = {}
            if ranking_input in ("clip_motion_blur", "clip_motion_tilt"):
                strengths["motion_blur_penalized"] = np.asarray([subject_motion_blur(image) or 0.0 for image in images])
            if ranking_input in ("clip_tilt", "clip_motion_tilt"):
                strengths["tilt_penalized"] = np.asarray([tilt_penalty(image) for image in images])
            if penalty_flags is not None:
                penalty_flags.update({name: strength > 0 for name, strength in strengths.items()})
            penalty = np.minimum(1.0, sum(strengths.values()))
            used = penalty > 0
            if used.any():
                scores = 0.95 * scores - 0.05 * penalty
        return scores, used, np.ones(len(images))

    full, subject, completeness = [], [], []
    for image in images:
        laplacian = _laplacian(_gray(np.asarray(image, dtype=np.float32)))
        full.append(float(np.log10(1.0 + laplacian.var())))
        local, coverage = subject_quality(image, laplacian)
        subject.append(np.nan if local is None else local)
        completeness.append(coverage)
    completeness = np.asarray(completeness)
    scores, usable = blend_scores(clip, np.asarray(full), np.asarray(subject), completeness)
    return scores, usable, completeness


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


def _save_clip_ranker(model, out_model, *, ranking_input):
    model.ranking_input = ranking_input
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_model)
    floors = getattr(model, "two_candidate_score_floors", None)
    if floors is not None:
        clip_floor, sharpness_floor = floors
        print(f"双候选组标准差下限为CLIP={clip_floor:.6g}、全图清晰度={sharpness_floor:.6g}")
    print(f"CLIP候选排序模型：{out_model}")


def train_clip_ranker(data_dir, out_model, *, ranking_input="clip"):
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
    win, lose = build_pairs(feats, pairs, SimpleNamespace(winner_col="winner", loser_col="loser"))
    if len(win) != len(pairs):
        raise ValueError("偏好对中有候选图未找到。")

    classifier = get_classifier()
    embeddings = []
    calibration_groups = []
    for group, names in candidates.items():
        images = [load_candidate_image(data_dir / "train_groups" / group / name, prepared=True) for name in names]
        encoded = classifier.encode_images(images).cpu().numpy()
        embeddings.append(encoded)
        if ranking_input == "clip_motion_tilt" and len(names) == 2:
            calibration_groups.append(CandidateGroup(group, names, winners[group], images, encoded))
    model = _fit_clip_ranker(np.vstack(embeddings), win, lose)
    _calibrate_two_candidate_scores(model, calibration_groups)
    print(f"训练集：{len(groups)}组，{len(feats)}张图，{len(win)}条偏好对")
    _save_clip_ranker(model, out_model, ranking_input=ranking_input)


@dataclass
class CandidateGroup:
    group_id: str
    names: list[str]
    preferred: str
    images: list[Image.Image]
    embeddings: np.ndarray


def _load_prepared_groups(prepared_dir):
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
        embeddings = classifier.encode_images(images).cpu().numpy()
        groups.append(CandidateGroup(folder.name, names, preferred, images, embeddings))
    return groups


def _fit_preference_groups(groups, *, ranking_input="clip"):
    win, lose = [], []
    offset = 0
    for group in groups:
        winner = group.names.index(group.preferred)
        for index in range(len(group.names)):
            if index != winner:
                win.append(offset + winner)
                lose.append(offset + index)
        offset += len(group.names)
    model = _fit_clip_ranker(np.vstack([group.embeddings for group in groups]), win, lose)
    if ranking_input == "clip_motion_tilt":
        _calibrate_two_candidate_scores(model, groups)
    return model


def cross_validate_groups(groups, *, ranking_input="clip"):
    """留出整组，给每组生成一次仅由其余拍摄组训练后的排名。"""
    results = []
    for held_out in groups:
        training = [group for group in groups if group.group_id != held_out.group_id]
        model = _fit_preference_groups(training, ranking_input=ranking_input)
        penalty_flags = {}
        scores, used, _ = score_images(held_out.images, held_out.embeddings, model,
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
        if ranking_input == "clip_composition":
            row["composition_scored_images"] = int(used.sum())
        elif ranking_input == "clip_edge_clutter":
            row["edge_penalized_images"] = int(used.sum())
        row.update({f"{name}_images": int(flags.sum()) for name, flags in penalty_flags.items()})
        results.append(row)
    return pd.DataFrame(results)


def cross_validate_and_train(data_dir, out_model, cv_results, *, ranking_input="clip"):
    groups = _load_prepared_groups(data_dir / "prepared")
    results = cross_validate_groups(groups, ranking_input=ranking_input)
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
    _save_clip_ranker(model, out_model, ranking_input=ranking_input)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="统一导出的训练数据目录")
    parser.add_argument("--out-model", type=Path, help="候选模型保存路径")
    parser.add_argument("--cross-validate", action="store_true", help="对prepared中的全部拍摄组做留一组交叉验证并重训")
    parser.add_argument("--cv-results", type=Path, help="留一组交叉验证明细CSV路径")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-sharpness", dest="ranking_input", action="store_const", const="clip_full",
                      help="CLIP和全图清晰度各占50%")
    mode.add_argument("--composition", dest="ranking_input", action="store_const", const="clip_composition",
                      help="低权重加入主体占比和边距")
    mode.add_argument("--edge-clutter", dest="ranking_input", action="store_const", const="clip_edge_clutter",
                      help="对局部突兀的画框边缘施加最多5%的扣分")
    mode.add_argument("--motion-blur", dest="ranking_input", action="store_const", const="clip_motion_blur",
                      help="对可靠主体内的明显方向性拖影施加最多5%的扣分")
    mode.add_argument("--tilt", dest="ranking_input", action="store_const", const="clip_tilt",
                      help="用较长的近水平或近垂直参照线检查倾斜，最多扣5%")
    mode.add_argument("--motion-tilt", dest="ranking_input", action="store_const", const="clip_motion_tilt",
                      help="分别检查主体拖影和画面倾斜，两项合计最多扣5%")
    parser.set_defaults(ranking_input="clip")
    args = parser.parse_args()
    ranking_input = args.ranking_input
    model_name = "rank_model_clip_subject" if ranking_input == "clip" else f"rank_model_{ranking_input}"
    try:
        if args.cross_validate:
            out_model = args.out_model or args.data_dir / f"{model_name}_all_groups.pkl"
            cv_name = "leave_one_group_out.csv" if ranking_input == "clip" else f"leave_one_group_out_{ranking_input}.csv"
            cv_results = args.cv_results or args.data_dir / cv_name
            if out_model.resolve() == cv_results.resolve():
                parser.error("模型和交叉验证明细须使用不同的文件路径。")
            cross_validate_and_train(args.data_dir, out_model, cv_results, ranking_input=ranking_input)
        else:
            if args.cv_results is not None:
                parser.error("--cv-results与--cross-validate配合使用。")
            out_model = args.out_model or args.data_dir / f"{model_name}.pkl"
            train_clip_ranker(args.data_dir, out_model, ranking_input=ranking_input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
