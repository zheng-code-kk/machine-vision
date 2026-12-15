"""第二层消融：改表征、改训练规模、改场景来源。每项单独跑，比第一层慢。

前置同上：
    python -m preprocessing.prepare_candidates testA data-dual/prepared --testa-gt

用法：
    python -m experiments.ablation_model l2            # L2 正则强度
    python -m experiments.ablation_model pairs         # 训练对规模
    python -m experiments.ablation_model coverage      # 同等偏好对数量下的训练组覆盖率
    python -m experiments.ablation_model pixels        # 像素/手工特征基线（完全不用CLIP）
    python -m experiments.ablation_model random-clip   # 随机初始化CLIP（破坏预训练语义）
    python -m experiments.ablation_model oracle        # 用真值场景（场景识别的上界）

产物：results/ablation_model_<command>.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import core.clip_ranker as cr
from core.project_paths import ROOT_DIR
from features.image_features import rank_table

OUT_DIR = ROOT_DIR / "results"


# ---------------------------------------------------------------- 工具


def load_groups(data_dir: Path):
    return cr._load_prepared_groups(data_dir / "prepared", dual_view=True)


def summarize(ranks, sizes):
    ranks = np.asarray(ranks, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    return {
        "top1": int((ranks <= 1).sum()),
        "top3": int((ranks <= 3).sum()),
        "mean_rank": round(float(ranks.mean()), 3),
        "pairwise": round(float(((sizes - ranks) / (sizes - 1)).mean()), 4),
    }


def rank_from_scores(names, preferred, scores):
    table = rank_table(pd.DataFrame({"image_name": names, "score": scores}))
    return int(table.loc[table.image_name.eq(preferred), "rank"].iloc[0])


def all_pairs(groups, ratio=1.0, rng=None, *, cover=False):
    """每组“选中图 vs 其余每张”，可选按比例抽样偏好对。"""
    win, lose = [], []
    group_ranges = []
    offset = 0
    for group in groups:
        start = len(win)
        winner = group.names.index(group.preferred)
        for index in range(len(group.names)):
            if index != winner:
                win.append(offset + winner)
                lose.append(offset + index)
        group_ranges.append(range(start, len(win)))
        offset += len(group.names)
    if ratio < 1.0:
        if rng is None:
            raise ValueError("抽样时须传入随机数生成器。")
        keep = max(1, round(len(win) * ratio))
        if cover:
            if keep < len(group_ranges):
                raise ValueError(f"每折只有{keep}对，无法覆盖{len(group_ranges)}个训练组。")
            # 每组先取一对，再从未选中的偏好对中无放回补足同一折的预算。
            first = [rng.choice(indices) for indices in group_ranges]
            remaining = np.setdiff1d(np.arange(len(win)), first)
            extra = rng.choice(remaining, size=keep - len(first), replace=False)
            picked = np.concatenate((first, extra))
        else:
            picked = rng.choice(len(win), size=keep, replace=False)
        win = [win[i] for i in picked]
        lose = [lose[i] for i in picked]
    return win, lose


def save(frame: pd.DataFrame, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"ablation_model_{name}.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n{path}")


# ---------------------------------------------------------------- L2 正则


def run_l2(data_dir: Path) -> None:
    from core.ranker import SceneConditionalRanker

    groups = load_groups(data_dir)
    rows = []
    for l2 in (0.01, 0.1, 1.0, 10.0, 100.0):
        def fit(embeddings, win, lose, l2=l2):
            model = SceneConditionalRanker(l2=l2, lr=0.05, epochs=200, seed=42)
            model.fit(embeddings, None, win, lose)
            return model

        saved = cr._fit_clip_ranker
        cr._fit_clip_ranker = fit
        try:
            table = cr.cross_validate_groups(groups, ranking_input="clip_dual_view")
        finally:
            cr._fit_clip_ranker = saved

        rows.append({"l2": l2, **summarize(table.preferred_rank.values, table.n_images.values)})
        print(f"l2={l2}: Top-1={rows[-1]['top1']}/20")

    save(pd.DataFrame(rows), "l2")


# ---------------------------------------------------------------- 训练对规模


PAIR_RATIOS = (1.0, 0.75, 0.5, 0.25)


def pair_folds(groups, ratio, seed, *, cover=False):
    """同一种抽样方法、比例和种子下，按组顺序连续抽样，逐折重训排序头。"""
    rng = np.random.default_rng(seed)
    for held in groups:
        training = [g for g in groups if g.group_id != held.group_id]
        win, lose = all_pairs(training, ratio, rng, cover=cover)
        model = cr._fit_views(training, win, lose, "clip_dual_view")
        scores, _, _ = cr.score_images(held.images, held.embeddings, model,
                                       ranking_input="clip_dual_view")
        rank = rank_from_scores(held.names, held.preferred, scores)
        yield {
            "sampling": "cover" if cover else "pool",
            "ratio": ratio, "seed": seed, "held_out": held.group_id,
            "training_pairs": len(win),
            # 每组只有一个选中图，其在拼接后的训练数组中有唯一索引。
            "groups_with_pairs": len(set(win)),
            "truth_rank": rank, "top1_hit": int(rank == 1), "top3_hit": int(rank <= 3),
        }


def run_pairs(data_dir: Path, seeds: int = 3) -> None:
    groups = load_groups(data_dir)
    sizes = [len(g.names) for g in groups]
    rows = []
    for ratio in PAIR_RATIOS:
        per_seed = []
        for seed in range(seeds):
            ranks = [fold["truth_rank"] for fold in pair_folds(groups, ratio, seed)]
            per_seed.append(summarize(ranks, sizes))
        row = {"pair_ratio": ratio,
               "pairs": int(round(sum(len(g.names) - 1 for g in groups) * ratio)),
               "seed_top1": "/".join(str(s["top1"]) for s in per_seed)}
        row["top1"] = round(float(np.mean([s["top1"] for s in per_seed])), 2)
        row["top3"] = round(float(np.mean([s["top3"] for s in per_seed])), 2)
        row["mean_rank"] = round(float(np.mean([s["mean_rank"] for s in per_seed])), 3)
        row["pairwise"] = round(float(np.mean([s["pairwise"] for s in per_seed])), 4)
        rows.append(row)
        print(f"保留{ratio:.0%}偏好对：{row['seed_top1']} 均值={row['top1']}")
    save(pd.DataFrame(rows), "pairs")


def evaluate_coverage(groups):
    """保留训练规模实验的四档基线，在25%下增加等量的逐组抽样。"""
    settings = [("pool", ratio) for ratio in PAIR_RATIOS] + [("cover", 0.25)]
    return pd.DataFrame(
        fold
        for mode, ratio in settings
        for seed in range(3)
        for fold in pair_folds(groups, ratio, seed, cover=mode == "cover")
    )


def summarize_coverage(folds):
    rows = []
    for (mode, ratio), block in folds.groupby(["sampling", "ratio"], sort=False):
        counts = block.groupby("seed")[["top1_hit", "top3_hit"]].sum()
        n_groups = block.held_out.nunique()
        covered = block.groups_with_pairs.mean()
        rows.append({
            "sampling": mode, "ratio": ratio,
            "pairs_min": block.training_pairs.min(), "pairs_max": block.training_pairs.max(),
            "training_groups": n_groups - 1, "mean_groups_with_pairs": round(covered, 2),
            "coverage_pct": round(100 * covered / (n_groups - 1), 1),
            "seed_top1": "/".join(counts.top1_hit.astype(str)),
            "seed_top3": "/".join(counts.top3_hit.astype(str)),
            "top1": round(counts.top1_hit.mean(), 2), "top3": round(counts.top3_hit.mean(), 2),
            "mean_rank": round(block.truth_rank.mean(), 3),
        })
    return pd.DataFrame(rows)


def run_coverage(data_dir: Path) -> None:
    folds = evaluate_coverage(load_groups(data_dir))
    summary = summarize_coverage(folds)
    save(folds, "coverage_folds")
    save(summary, "coverage")
    print(summary.to_string(index=False))


# ---------------------------------------------------------------- 像素基线


def _pixel_feature(image, size: int = 16):
    grid = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BOX),
                      dtype=np.float64) / 255.0
    array = np.asarray(image, dtype=np.float64) / 255.0
    extra = np.asarray([
        float(array.std()),
        float(np.abs(array[..., 0] - array[..., 1]).mean()
              + np.abs(array[..., 2] - array[..., 1]).mean()),
        cr._full_image_sharpness(image),
    ])
    vector = np.concatenate([grid.ravel(), extra])
    return vector / (np.linalg.norm(vector) + 1e-8)


def run_pixels(data_dir: Path) -> None:
    groups = load_groups(data_dir)
    features = {g.group_id: np.vstack([_pixel_feature(im) for im in g.images]) for g in groups}

    ranks, sizes = [], []
    for held in groups:
        training = [g for g in groups if g.group_id != held.group_id]
        win_fold, lose_fold = all_pairs(training)
        emb = np.vstack([features[g.group_id] for g in training])
        model = cr._fit_clip_ranker(emb, win_fold, lose_fold)
        scores = model.predict_scores(features[held.group_id], None)
        ranks.append(rank_from_scores(held.names, held.preferred, scores))
        sizes.append(len(held.names))
        print(f"  {held.group_id} 名次={ranks[-1]}")

    row = {"features": f"16x16灰度+3统计（{features[groups[0].group_id].shape[1]}维）"}
    row.update(summarize(ranks, sizes))
    save(pd.DataFrame([row]), "pixels")
    print(f"像素基线：Top-1={row['top1']}/20，Top-3={row['top3']}/20")


# ---------------------------------------------------------------- 随机初始化 CLIP


def run_random_clip(data_dir: Path, seeds=(0, 1, 2)) -> None:
    import torch, transformers
    from transformers import CLIPModel
    from core.scene_classifier import get_classifier
    print("torch", torch.__version__, "transformers", transformers.__version__)
    processor = get_classifier().pil_processor
    config = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").config
    inner = processor.image_processor
    size, padding = inner.crop_size, tuple(round(v * 255) for v in inner.image_mean)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = CLIPModel(config).eval()
        def encode(images, _m=model):
            inputs = processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                pooled = _m.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
                feats = _m.visual_projection(pooled)
            return feats / feats.norm(dim=-1, keepdim=True)
        def fake_encode(_classifier, images, *, full_frame=False, dual_view=False, _e=encode):
            padded = [ImageOps.pad(im, (size["width"], size["height"]),
                                   method=Image.Resampling.BICUBIC, color=padding) for im in images]
            if dual_view:
                return torch.stack((_e(images), _e(padded)), dim=1)
            return _e(padded) if full_frame else _e(images)
        saved = cr.encode_candidates
        cr.encode_candidates = fake_encode
        try:
            groups = cr._load_prepared_groups(data_dir / "prepared", dual_view=True)
            table = cr.cross_validate_groups(groups, ranking_input="clip_dual_view")
        finally:
            cr.encode_candidates = saved
        row = {"encoder": "随机初始化ViT-B/32", "seed": seed}
        row.update(summarize(table.preferred_rank.values, table.n_images.values))
        rows.append(row)
        print(f"seed={seed}: Top-1={row['top1']}/20  Top-3={row['top3']}/20")
    df = pd.DataFrame(rows)
    df["top1_mean"] = round(df.top1.mean(), 3)
    df["top3_mean"] = round(df.top3.mean(), 3)
    save(df, "random_clip")



# ---------------------------------------------------------------- Oracle 场景


def _scene_labels():
    path = ROOT_DIR / "data" / "train_scene_labels.csv"
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    columns = list(table.columns)
    group_col = next((c for c in columns if c.lower() in {"group_id", "group", "组", "组号"}), columns[0])
    label_col = next((c for c in columns if c.lower() in {"scene", "scenes", "场景", "标签", "主场景"}),
                     columns[1] if len(columns) > 1 else columns[0])
    labels = {}
    for _, row in table.iterrows():
        truth = [scene for scene in cr.SCENES if scene in row[label_col]]
        if row[group_col].strip() and truth:
            labels[row[group_col].strip()] = truth
    return labels


def run_oracle(data_dir: Path) -> None:
    labels = _scene_labels()
    groups = load_groups(data_dir)
    rows = []
    for name, use_truth in (("CLIP零样本场景", False), ("真值场景(Oracle)", True)):
        ranks, sizes, covered = [], [], 0
        for held in groups:
            truth = labels.get(held.group_id)
            if truth is None:
                continue
            training = [g for g in groups if g.group_id != held.group_id]
            model = cr._fit_preference_groups(training, ranking_input="clip_scene_adaptive")
            probs = None
            if use_truth:
                vector = np.array([1.0 if scene in truth else 0.0 for scene in cr.SCENES])
                probs = vector / vector.sum()
            scores, _, _ = cr.score_images(held.images, held.embeddings, model,
                                           ranking_input="clip_scene_adaptive", scene_probs=probs)
            ranks.append(rank_from_scores(held.names, held.preferred, scores))
            sizes.append(len(held.names))
            covered += 1
        row = {"scene_source": name, "groups": covered}
        row.update(summarize(ranks, sizes))
        rows.append(row)
        print(f"{name}：Top-1={row['top1']}/{covered}")

    save(pd.DataFrame(rows), "oracle")


# ---------------------------------------------------------------- 入口


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["l2", "pairs", "coverage", "pixels", "random-clip", "oracle"])
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data-dual")
    args = parser.parse_args()

    handlers = {
        "l2": run_l2,
        "pairs": run_pairs,
        "coverage": run_coverage,
        "pixels": run_pixels,
        "random-clip": run_random_clip,
        "oracle": run_oracle,
    }
    handlers[args.command](args.data_dir)


if __name__ == "__main__":
    main()
#（注：内容由AI生成）