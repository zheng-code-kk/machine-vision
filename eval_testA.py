"""在测试集A（20 组带 GT.jpg）上自检：场景识别 -> 打分 -> 是否选中 GT。

用法：python eval_testA.py --image-dir /path/to/testA

注意：这是 A 自己的链路自检，不是最终成绩；测试集B的选片结果由 C 统一提交。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from features import extract_folder
from project_paths import DATA_DIR, MODEL_PATH
from ranker import SceneConditionalRanker, predict_scores
from scene_classifier import ClipSceneClassifier, heuristic_probs, list_groups

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", default=str(DATA_DIR / "testA"))
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--method", choices=["auto", "clip", "heuristic"], default="auto")
    ap.add_argument("--out", default="eval_testA.csv")
    ap.add_argument("--max-per-group", type=int, default=6, help="场景投票每组用几张图，与 scene_classifier 保持一致")
    args = ap.parse_args()

    model = SceneConditionalRanker.load(args.model)
    clf = None
    if args.method in ("auto", "clip"):
        try:
            clf = ClipSceneClassifier()
        except Exception as e:
            print(f"[警告] CLIP 不可用（{type(e).__name__}），改用启发式分类器")
            clf = None

    groups = list_groups(args.image_dir)
    rows, hit1, hit3 = [], 0, 0

    for gid, files in groups:
        files = [f for f in files if f.lower().endswith(IMG_EXT)]
        if not files:
            continue
        paths = [os.path.join(args.image_dir, gid, f) for f in files]
        vote_paths = paths[: args.max_per_group]

        if clf is not None:
            probs = clf.image_probs(vote_paths).mean(axis=0)
        else:
            probs = np.mean([heuristic_probs(extract_folder_one(p)) for p in vote_paths], axis=0)
        scene = {s: float(p) for s, p in zip(["人像", "风景", "建筑", "街拍", "弱光"], probs)}

        df = extract_folder(os.path.join(args.image_dir, gid))
        scores = predict_scores(df, scene, model=model)
        order = np.argsort(-scores)
        names = df["image_name"].tolist()
        rank = {names[i]: r + 1 for r, i in enumerate(order)}

        gt_rank = rank.get("GT.jpg")
        if gt_rank == 1:
            hit1 += 1
        if gt_rank is not None and gt_rank <= 3:
            hit3 += 1

        rows.append({
            "group_id": gid,
            "scene": "、".join(f"{k}{v:.2f}" for k, v in sorted(scene.items(), key=lambda x: -x[1])[:2]),
            "top1": names[order[0]],
            "gt_rank": gt_rank,
            "correct": int(gt_rank == 1),
        })
        print(f"{gid}: 选中 {names[order[0]]}   GT 排名 {gt_rank}")

    n = len(rows)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nTop-1 {hit1}/{n} = {hit1 / n:.2f}   Top-3 {hit3}/{n} = {hit3 / n:.2f}")
    print(f"明细 -> {args.out}")


def extract_folder_one(path):
    from features import extract_features
    return extract_features(path)


if __name__ == "__main__":
    main()
