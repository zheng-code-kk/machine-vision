"""用特征表、组内偏好对和场景标注训练手工特征排序模型。"""
from __future__ import annotations

import argparse
import datetime as dt
import random
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd

from project_paths import DATA_DIR, LEGACY_MODEL_PATH, ROOT_DIR
from ranker import SCENE_ALIASES, SceneConditionalRanker, canonical_scene, ranking_feature_columns


def fail(msg: str):
    print(f"[校验失败] {msg}")
    sys.exit(1)


def load_tables(args):
    feats = pd.read_csv(args.features, encoding="utf-8-sig")
    pairs = pd.read_csv(args.pairs, encoding="utf-8-sig")
    labels = pd.read_csv(args.labels, encoding="utf-8-sig")

    for name, table, required in (
        ("特征表", feats, ("group_id", "image_name")),
        ("偏好对表", pairs, ("group_id", args.winner_col, args.loser_col)),
        ("场景标签表", labels, ("group_id", args.scene_col)),
    ):
        missing = [col for col in required if col not in table]
        if missing:
            fail(f"{name}缺少列：{missing}")

    feature_cols = ranking_feature_columns(feats.columns)
    if not feature_cols:
        fail("特征表里没有数值特征列")

    na = feats[feature_cols].isna().sum()
    if na.sum() > 0:
        fail(f"特征表存在缺失值：{na[na > 0].to_dict()}")

    groups = sorted(feats["group_id"].astype(str).unique())
    leaked = [g for g in groups if str(g).lower().startswith("val")]
    if leaked and not args.allow_val:
        fail(f"训练特征表包含验证组：{leaked}。")
    if not args.allow_val and len(groups) != 15:
        print(f"[警告] 当前有{len(groups)}个训练组，默认划分为15组。请检查输入清单。")

    return feats, pairs, labels, feature_cols, groups


def build_pairs(feats: pd.DataFrame, pairs: pd.DataFrame, args) -> Tuple[List[int], List[int]]:
    idx = {(str(r.group_id), str(r.image_name)): i for i, r in enumerate(feats.itertuples())}
    win, lose, bad = [], [], 0
    for r in pairs.itertuples():
        g = str(getattr(r, "group_id"))
        k_w = (g, str(getattr(r, args.winner_col)))
        k_l = (g, str(getattr(r, args.loser_col)))
        if k_w not in idx or k_l not in idx:
            bad += 1
            continue
        win.append(idx[k_w])
        lose.append(idx[k_l])
    if not win:
        fail("没有一条偏好对能对上特征表的 (group_id, image_name)，请检查文件名是否一致")
    if bad:
        print(f"[警告] {bad} 条偏好对在特征表中找不到对应图片，已跳过")
    return win, lose


def build_scene_map(labels: pd.DataFrame, scene_col: str) -> dict[str, str | dict[str, float]]:
    """将组级主场景和可选次场景转换为排序模型接受的标签。"""
    group_ids = labels["group_id"].astype(str)
    primary = labels[scene_col].fillna("").astype(str).str.strip().str.lower()
    secondary = labels.get("secondary_scene", pd.Series("", index=labels.index))
    secondary = secondary.fillna("").astype(str).str.strip().str.lower()
    scene_map = {}
    for group_id, main, other in zip(group_ids, primary, secondary):
        if group_id in scene_map:
            fail(f"{group_id}存在重复的场景标签行")
        if not main:
            fail(f"{group_id}缺少主场景")
        if main not in SCENE_ALIASES or (other and other not in SCENE_ALIASES):
            fail(f"{group_id}的主场景或次场景无效：{main}、{other}")
        main_scene = SCENE_ALIASES[main]
        if not other:
            scene_map[group_id] = main_scene
            continue
        secondary_scene = SCENE_ALIASES[other]
        if main_scene == secondary_scene:
            fail(f"{group_id}的主场景和次场景重复：{main_scene}")
        scene_map[group_id] = {main_scene: 0.7, secondary_scene: 0.3}
    return scene_map


def cv_evaluate(model_args, feats, scene_full, win, lose, groups):
    """按拍摄组交叉验证，返回每折的偏好对准确率和首选命中情况。"""
    g_arr = feats["group_id"].astype(str).to_numpy()
    win_a, lose_a = np.asarray(win), np.asarray(lose)
    accs, top1 = [], []

    def subset_pairs(mask):
        # 每对照片来自同一组。切分后要把原表行号换成子表行号。
        local = np.cumsum(mask) - 1
        keep = mask[win_a] & mask[lose_a]
        return local[win_a[keep]], local[lose_a[keep]]

    for group in groups:
        test = g_arr == group
        train_win, train_lose = subset_pairs(~test)
        test_win, test_lose = subset_pairs(test)
        if not len(train_win) or not len(test_win):
            continue

        model = SceneConditionalRanker(**model_args).fit(
            feats[~test], scene_full[~test], train_win, train_lose)
        scores = model.predict_scores(feats[test], scene_full[test])
        accs.append(float((scores[test_win] > scores[test_lose]).mean()))
        top1.append(float(np.argmax(scores) in test_win))

    return accs, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(DATA_DIR / "train_features.csv"))
    ap.add_argument("--pairs", default=str(DATA_DIR / "train_pairs.csv"))
    ap.add_argument("--labels", default=str(DATA_DIR / "train_scene_labels.csv"))
    ap.add_argument("--out-model", default=str(LEGACY_MODEL_PATH))
    ap.add_argument("--log", default=str(ROOT_DIR / "experiments" / "legacy" / "train_log.txt"))
    ap.add_argument("--winner-col", default="winner")
    ap.add_argument("--loser-col", default="loser")
    ap.add_argument("--scene-col", default="scene")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-val", action="store_true", help="调试时允许读取验证组")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    try:
        feats, pairs, labels, feature_cols, groups = load_tables(args)
    except FileNotFoundError as exc:
        ap.error(f"找不到训练输入：{exc.filename}。请检查--features、--pairs和--labels指定的路径。"
                 "如需新建数据集，请运行prepare_legacy_data.py并填写训练场景标签。")
    scene_map = build_scene_map(labels, args.scene_col)
    missing = [g for g in groups if g not in scene_map]
    if missing:
        fail(f"这些训练组没有场景标签：{missing}")

    scene_full = feats["group_id"].astype(str).map(scene_map).to_numpy()
    win, lose = build_pairs(feats, pairs, args)

    print(f"训练集 {len(groups)} 组 / {len(feats)} 张图 / {len(win)} 条偏好对 / {len(feature_cols)} 个特征")

    model_args = dict(l2=args.l2, lr=args.lr, epochs=args.epochs, seed=args.seed)
    accs, top1 = cv_evaluate(model_args, feats, scene_full, win, lose, groups)

    model = SceneConditionalRanker(**model_args).fit(feats, scene_full, win, lose)
    train_acc = model.pairwise_accuracy(feats, scene_full, win, lose)
    model.save(args.out_model)

    primary_labels = labels.loc[labels["group_id"].astype(str).isin(groups), args.scene_col]
    dual_count = sum(isinstance(scene_map[group], dict) for group in groups)
    lines = [
        f"训练时间: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"训练集: {len(groups)} 组 / {len(feats)} 张图 / {len(win)} 条偏好对",
        f"组: {groups}",
        f"主场景分布（按组）: {primary_labels.map(canonical_scene).value_counts().to_dict()}",
        f"双场景组: {dual_count}/{len(groups)}（主场景0.7，次场景0.3）",
        f"场景顺序: {list(model.scene_names)}",
        f"特征({len(feature_cols)}): {feature_cols}",
        f"模型: 场景条件化线性排序（Bradley-Terry 损失），l2={args.l2}, lr={args.lr}, "
        f"epochs={args.epochs}, seed={args.seed}",
        f"最终 loss: {model.history[-1]:.4f}",
        f"训练集 pairwise 准确率: {train_acc:.4f}",
        f"留一组CV pairwise 准确率: {np.mean(accs):.4f} ± {np.std(accs):.4f} (n={len(accs)})",
        f"留一组CV Top-1 选片一致率: {np.mean(top1):.4f}" if top1 else "留一组CV Top-1: 无有效样本",
        "Python: " + sys.version.split()[0],
    ]
    with open(args.log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n模型已保存: {args.out_model}\n日志: {args.log}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
