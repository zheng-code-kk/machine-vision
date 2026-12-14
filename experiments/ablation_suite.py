"""第一层消融：排序头固定，只扫描融合权重与缺陷扣分。

前置（仓库根目录，只需一次）：
    python -m preprocessing.prepare_candidates testA data-dual/prepared --testa-gt

用法：
    python -m experiments.ablation_suite cache     # 编码 + 逐折训练，约 1~3 分钟
    python -m experiments.ablation_suite sweep     # 扫全部配置，几秒出表
    python -m experiments.ablation_suite scene     # 场景识别准确率（读已有JSON，不需要重新编码）

产物：
    results/_ablation_cache.pkl          中间缓存，不要提交
    results/ablation_table.csv           主表
    results/ablation_random_weights.csv  随机权重的噪声带明细
    results/scene_accuracy.json          场景识别准确率
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import core.clip_ranker as cr
from core.project_paths import DATA_DIR, ROOT_DIR
from features.image_features import rank_table

CACHE_PATH = ROOT_DIR / "results" / "_ablation_cache.pkl"
TABLE_PATH = ROOT_DIR / "results" / "ablation_table.csv"
RANDOM_PATH = ROOT_DIR / "results" / "ablation_random_weights.csv"
SCENE_JSON = ROOT_DIR / "results" / "leave_one_group_out_scene_weights.json"
SCENE_OUT = ROOT_DIR / "results" / "scene_accuracy.json"

UNIFORM = {scene: (1 / 3, 1 / 3, 1 / 3) for scene in cr.SCENES}
FIXED = (0.55, 0.25, 0.20)


# ---------------------------------------------------------------- 缓存


def _zscore(values, floor=0.0):
    return (values - values.mean()) / max(values.std(), floor, 1e-8)


def build_cache(data_dir: Path) -> None:
    """每折只训练一次排序头，把三路归一化分数和缺陷强度缓存下来。"""
    from core.scene_classifier import get_classifier

    groups = cr._load_prepared_groups(data_dir / "prepared", dual_view=True)
    classifier = get_classifier()
    records = []
    for index, held in enumerate(groups, 1):
        training = [group for group in groups if group.group_id != held.group_id]
        model = cr._fit_preference_groups(training, ranking_input="clip_dual_view")

        size = len(held.names)
        floors = getattr(model, "two_candidate_score_floors", None) if size == 2 else None
        center_floor, sharpness_floor = floors or (0.0, 0.0)

        center = model.predict_scores(held.embeddings[:, 0, :], None)
        full_model = model.full_frame_ranker
        full_floor = (getattr(full_model, "two_candidate_score_floors", (0.0, 0.0))[0]
                      if size == 2 else 0.0)
        full = full_model.predict_scores(held.embeddings[:, 1, :], None)
        sharpness = np.asarray([cr._full_image_sharpness(image) for image in held.images])

        records.append({
            "group_id": held.group_id,
            "names": list(held.names),
            "preferred": held.preferred,
            "pref_idx": list(held.names).index(held.preferred),
            "scene_probs": np.asarray(cr.group_scene_probs(classifier, held.embeddings)),
            "cz": _zscore(center, center_floor),
            "fz": _zscore(full, full_floor),
            "sz": _zscore(sharpness, sharpness_floor),
            "blur": np.asarray([cr.subject_motion_blur(image) or 0.0 for image in held.images]),
            "tilt": np.asarray([cr.tilt_penalty(image) for image in held.images]),
            "n": size,
        })
        print(f"[{index}/{len(groups)}] {held.group_id}  {size}张", flush=True)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("wb") as handle:
        pickle.dump(records, handle)
    print(f"\n缓存完成：{CACHE_PATH}")
    print(f"共 {len(records)} 组 / {sum(r['n'] for r in records)} 张图")


def load_cache():
    if not CACHE_PATH.is_file():
        raise SystemExit("找不到缓存，先运行：python -m experiments.ablation_suite cache")
    with CACHE_PATH.open("rb") as handle:
        return pickle.load(handle)


# ---------------------------------------------------------------- 打分与排序


def fused(record, weights, alpha=0.05, use_blur=True, use_tilt=True):
    """复现 core.clip_ranker.score_images 的融合与条件式扣分。"""
    scores = (weights[0] * record["cz"] + weights[1] * record["fz"]
              + weights[2] * record["sz"])
    total = np.zeros(len(scores))
    if use_blur:
        total += record["blur"]
    if use_tilt:
        total += record["tilt"]
    penalty = np.minimum(1.0, total)
    if alpha > 0 and (penalty > 0).any():
        scores = (1.0 - alpha) * scores - alpha * penalty
    return scores


def rank_of(record, scores):
    order = np.argsort(-scores, kind="stable")
    return int(np.flatnonzero(order == record["pref_idx"])[0]) + 1


def summarize(ranks, records):
    ranks = np.asarray(ranks, dtype=float)
    sizes = np.asarray([r["n"] for r in records], dtype=float)
    return {
        "top1": int((ranks <= 1).sum()),
        "top3": int((ranks <= 3).sum()),
        "mean_rank": round(float(ranks.mean()), 3),
        "pairwise": round(float(((sizes - ranks) / (sizes - 1)).mean()), 4),
    }


def weight_for(record, spec):
    mode = spec.get("mode")
    if mode == "adaptive":
        return cr.adaptive_weights(record["scene_probs"])
    if mode == "uniform":
        return cr.adaptive_weights(record["scene_probs"], UNIFORM)
    return tuple(spec["weights"])


def run_config(records, spec, alpha=0.05):
    ranks = [rank_of(r, fused(r, weight_for(r, spec), alpha,
                              spec.get("use_blur", True), spec.get("use_tilt", True)))
             for r in records]
    return ranks


# ---------------------------------------------------------------- 主表


CONFIGS = [
    ("A1_仅中心裁剪", "视角权重", dict(weights=(1.0, 0.0, 0.0))),
    ("A2_仅完整画幅", "视角权重", dict(weights=(0.0, 1.0, 0.0))),
    ("A3_仅全图清晰度", "视角权重", dict(weights=(0.0, 0.0, 1.0))),
    ("A4_中心+完整", "视角权重", dict(weights=(0.70, 0.30, 0.0))),
    ("A5_中心+清晰度", "视角权重", dict(weights=(0.70, 0.0, 0.30))),
    ("A6_固定55-25-20", "视角权重", dict(weights=FIXED)),
    ("A7_场景自适应", "权重结构", dict(mode="adaptive")),
    ("A8_均匀权重", "权重结构", dict(mode="uniform")),
    ("C1_无缺陷扣分", "缺陷扣分", dict(weights=FIXED, alpha=0.0)),
    ("C2_仅拖影", "缺陷扣分", dict(weights=FIXED, use_tilt=False)),
    ("C3_仅倾斜", "缺陷扣分", dict(weights=FIXED, use_blur=False)),
    ("C4_完整扣分", "缺陷扣分", dict(weights=FIXED)),
    ("C5_扣分系数0.02", "扣分强度", dict(weights=FIXED, alpha=0.02)),
    ("C6_扣分系数0.10", "扣分强度", dict(weights=FIXED, alpha=0.10)),
    ("C7_扣分系数0.20", "扣分强度", dict(weights=FIXED, alpha=0.20)),
]


def sweep(trials: int = 200) -> None:
    records = load_cache()
    groups = [r["group_id"] for r in records]

    base = dict(zip(groups, run_config(records, dict(weights=FIXED))))

    # 自检：numpy 排序与 rank_table 必须一致，否则后续数字不可信
    mismatch = []
    for record in records:
        scores = fused(record, FIXED)
        table = rank_table(pd.DataFrame({"image_name": record["names"], "score": scores}))
        by_table = int(table.loc[table.image_name.eq(record["preferred"]), "rank"].iloc[0])
        if by_table != rank_of(record, scores):
            mismatch.append(record["group_id"])
    if mismatch:
        print(f"警告：与 rank_table 排序口径不一致 {mismatch}，结果请勿使用\n")

    rows = []
    for name, layer, spec in CONFIGS:
        alpha = spec.get("alpha", 0.05)
        ranks = run_config(records, spec, alpha)
        stats = summarize(ranks, records)
        rows.append({
            "config": name,
            "layer": layer,
            **stats,
            "changed": sum(1 for gid, k in zip(groups, ranks) if k != base[gid]),
            "gained": ",".join(gid for gid, k in zip(groups, ranks) if k == 1 and base[gid] > 1),
            "lost": ",".join(gid for gid, k in zip(groups, ranks) if base[gid] == 1 and k > 1),
        })

    # 随机权重噪声带
    rng = np.random.default_rng(0)
    random_rows = []
    for trial in range(trials):
        weights = tuple(rng.dirichlet(np.ones(3)))
        ranks = run_config(records, dict(weights=weights))
        random_rows.append({"trial": trial, **dict(zip(("w_center", "w_full", "w_sharp"), weights)),
                            **summarize(ranks, records)})
    random_frame = pd.DataFrame(random_rows)
    random_frame.to_csv(RANDOM_PATH, index=False, encoding="utf-8-sig")

    rows.append({
        "config": f"B1_随机权重{trials}次(均值)",
        "layer": "权重结构",
        "top1": round(float(random_frame.top1.mean()), 2),
        "top3": round(float(random_frame.top3.mean()), 2),
        "mean_rank": round(float(random_frame.mean_rank.mean()), 3),
        "pairwise": round(float(random_frame.pairwise.mean()), 4),
        "changed": "",
        "gained": f"Top-1 95分位={random_frame.top1.quantile(0.95):.1f}",
        "lost": f"最大={int(random_frame.top1.max())}",
    })

    frame = pd.DataFrame(rows)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLE_PATH, index=False, encoding="utf-8-sig")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(frame.to_string(index=False))

    lookup = dict(zip(frame.config, frame.top1))
    print("\n锚点校验")
    for name, expect in (("A6_固定55-25-20", 15), ("A7_场景自适应", 16)):
        got = lookup[name]
        print(f"  {name}: Top-1={got}  {'通过' if got == expect else f'不一致，应为 {expect}，先停下检查'}")

    print(f"\nTop-1 分布（随机权重）：均值 {random_frame.top1.mean():.2f}，"
          f"中位 {random_frame.top1.median():.0f}，95分位 {random_frame.top1.quantile(0.95):.0f}，"
          f"最大 {random_frame.top1.max()}")
    print(f"主表：{TABLE_PATH}")
    print(f"噪声带：{RANDOM_PATH}")


# ---------------------------------------------------------------- 场景识别准确率


def _scene_labels():
    path = DATA_DIR / "train_scene_labels.csv"
    if not path.is_file():
        raise SystemExit(f"找不到 {path}")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    columns = list(table.columns)
    group_col = next((c for c in columns if c.lower() in {"group_id", "group", "组", "组号"}), columns[0])
    label_col = next((c for c in columns if c.lower() in {"scene", "scenes", "场景", "标签", "主场景"}),
                     columns[1] if len(columns) > 1 else columns[0])
    labels = {}
    for _, row in table.iterrows():
        group = row[group_col].strip()
        truth = {scene for scene in cr.SCENES if scene in row[label_col]}
        if group and truth:
            labels[group] = truth
    return labels


def scene_accuracy() -> None:
    if not SCENE_JSON.is_file():
        raise SystemExit(f"找不到 {SCENE_JSON}，先运行 python -m evaluation.evaluate_scene_weights")
    report = json.loads(SCENE_JSON.read_text(encoding="utf-8"))
    predicted = {}
    for row in report["details"]:
        predicted[row["group_id"]] = row["clip"]["scene_probs"]

    labels = _scene_labels()
    hits, ranks, detail = 0, [], []
    for group, truth in sorted(labels.items()):
        probs = predicted.get(group)
        if probs is None:
            continue
        order = sorted(cr.SCENES, key=lambda scene: -probs.get(scene, 0.0))
        top1 = order[0]
        best = min(order.index(scene) + 1 for scene in truth)
        hits += int(top1 in truth)
        ranks.append(best)
        detail.append({"group_id": group, "predicted": top1,
                       "truth": "/".join(sorted(truth)),
                       "rank_of_truth": best,
                       "probs": {k: round(float(v), 4) for k, v in probs.items()}})

    total = len(ranks)
    result = {
        "groups_labeled": len(labels),
        "groups_evaluated": total,
        "top1_hits": hits,
        "top1_accuracy": round(hits / total, 4) if total else 0.0,
        "mean_rank_of_truth": round(float(np.mean(ranks)), 3) if ranks else None,
        "detail": detail,
    }
    SCENE_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCENE_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"有标注组：{len(labels)}，可对比：{total}")
    print(f"场景识别 Top-1：{hits}/{total}" + (f"（{hits / total:.1%}）" if total else ""))
    print(f"真实场景平均名次：{result['mean_rank_of_truth']}")
    for item in detail:
        mark = "" if item["rank_of_truth"] == 1 else "   ← 未命中"
        print(f"  {item['group_id']}  预测={item['predicted']}  真值={item['truth']}"
              f"  名次={item['rank_of_truth']}{mark}")
    print(f"\n明细：{SCENE_OUT}")


# ---------------------------------------------------------------- 入口


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["cache", "sweep", "scene"])
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data-dual",
                        help="含 prepared/ 的数据目录，默认 data-dual")
    parser.add_argument("--trials", type=int, default=200, help="随机权重采样次数")
    args = parser.parse_args()

    if args.command == "cache":
        build_cache(args.data_dir)
    elif args.command == "sweep":
        sweep(args.trials)
    else:
        scene_accuracy()


if __name__ == "__main__":
    main()
#（注：内容由AI生成）