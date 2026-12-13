"""在测试集A（20 组带 GT.jpg）上自检：场景识别 -> 打分 -> GT 排第几。

用法：
    python eval_testA.py
    python eval_testA.py --model rank_model.pkl --labels scene_labels_testA.csv

修复要点：
1. 原来用两套扩展名规则各列一次文件、再按下标取 names[i]，大写 .JPG 会让名单少一项、
   分数整体错位；现在统一走 features.list_images，分数按行贴回同一张表，GT 按名字查。
2. 支持 --labels 复用 scene_classifier 产出的 CSV，同一批图不必反复跑 CLIP。
3. 空目录 / 没有有效图片组时给提示，不再除以零崩溃。
评测口径与 evaluate.py 一致：GT.jpg 参与排序，看它是否排第一。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from features import (attach_scores, ensure_same_images, extract_folder,
                      find_gt, list_images, rank_table)
from pipeline import run_pipeline
from prepare_candidates import load_preferences, preferred_candidate
from project_paths import MODEL_PATH, TESTA_DIR
from ranker import CLIP_RANKING_INPUTS, SceneConditionalRanker, predict_scores
from scene_classifier import SCENES, SCENE_METHODS, SCENE_SCHEMA, UNKNOWN_SCENE, get_scene_probs, probs_to_scene


def _group_dirs(root: str):
    subs = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    if subs:
        return [(d, os.path.join(root, d)) for d in subs]
    return [(os.path.basename(os.path.abspath(root)), root)]


def _parse_soft(text: str) -> dict:
    """把 "森林0.85;建筑0.11" 解析成 {"森林":0.85,"建筑":0.11}。"""
    out = {}
    for part in str(text).split(";"):
        part = part.strip()
        if not part:
            continue
        for scene in SCENES:
            if part.startswith(scene):
                value = float(part[len(scene):])
                if not 0 <= value <= 1:
                    raise ValueError(f"场景概率超出范围：{part}")
                out[scene] = value
                break
        else:
            raise ValueError(f"无法识别软标签：{part}")
    return out


def _load_labels(path: str) -> dict:
    """读 scene_classifier 产出的 CSV：优先用 soft_label，退回 scene 字符串。"""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "method" in df.columns and "scene_schema" not in df.columns:
        raise ValueError(f"{path}使用旧场景定义，请重新生成场景结果。")
    if "scene_schema" in df.columns and not df["scene_schema"].eq(SCENE_SCHEMA).all():
        raise ValueError(f"{path}的场景定义与当前代码不一致，请重新生成场景结果。")
    labels = {}
    for _, r in df.iterrows():
        scene = r["scene"]
        soft = _parse_soft(r.get("soft_label", ""))
        if scene not in (*SCENES, UNKNOWN_SCENE):
            raise ValueError(f"{path}包含未知场景：{scene}")
        labels[r["group_id"]] = soft or ({scene: 1.0} if scene != UNKNOWN_SCENE else {})
    print(f"复用场景标签：{path}（{len(labels)}组）")
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", default=str(TESTA_DIR))
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--method", choices=SCENE_METHODS, default="auto")
    ap.add_argument("--labels", default="", help="复用已算好的场景标签CSV")
    ap.add_argument("--preferences", type=Path, help="从选中图清单读取真值")
    ap.add_argument("--prepared", action="store_true", help="CLIP候选模型的输入已统一导出")
    ap.add_argument("--save-labels", default="", help="把本次场景结果存成 CSV，供下次 --labels 复用")
    ap.add_argument("--out", default="eval_testA.csv")
    ap.add_argument("--max-per-group", type=int, default=6, help="场景投票每组用几张图")
    args = ap.parse_args()

    if not os.path.isdir(args.image_dir):
        print(f"[错误] 图片目录不存在：{args.image_dir}")
        sys.exit(1)

    print(f"评测模型：{Path(args.model).resolve()}")
    if Path(args.image_dir).resolve() == TESTA_DIR and Path(args.model).resolve() == MODEL_PATH:
        print("双视角模型已用全部testA训练。以下为训练集自检，留一组交叉验证请运行clip_ranker.py。")
    try:
        model = SceneConditionalRanker.load(args.model)
        precomputed = _load_labels(args.labels) if args.labels else {}
        preferences = load_preferences(args.preferences) if args.preferences is not None else None
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    rows, label_rows, hit1, hit3, n = [], [], 0, 0, 0
    use_clip = getattr(model, "ranking_input", None) in CLIP_RANKING_INPUTS

    for gid, gdir in _group_dirs(args.image_dir):
        names = list_images(gdir)
        if preferences is not None:
            try:
                gts = [preferred_candidate(gid, names, preferences)]
            except ValueError as exc:
                ap.error(str(exc))
        else:
            gts = find_gt(names)
        if not names:
            continue

        if use_clip:
            result = run_pipeline(gdir, model_path=args.model, prepared=args.prepared, llava_model=None)
            if "error" in result:
                ap.error(f"{gid}评测失败：{result['error']}")

        # 场景标签可单独复用，候选模型仍使用CLIP图像特征打分。
        if gid in precomputed:
            scene = precomputed[gid]
            method = "reused" if scene else "global"
        elif use_clip:
            scene = result["scene_probs"] if args.method not in ("global", "heuristic") else {}
            method = "clip" if scene else "global"
        else:
            vote_paths = [os.path.join(gdir, f) for f in names[: args.max_per_group]]
            probs, method = get_scene_probs(vote_paths, method=args.method)
            scene = probs_to_scene(probs)

        label_rows.append({
            "group_id": gid,
            "scene": max(scene, key=scene.get, default=UNKNOWN_SCENE),
            "soft_label": ";".join(f"{k}{v:.6f}" for k, v in
                                   sorted(scene.items(), key=lambda x: -x[1])),
            "method": method,
            "scene_schema": SCENE_SCHEMA,
        })

        # 2) 特征 + 分数：同一张表，按行对齐，长度不符直接抛错
        if use_clip:
            df = pd.DataFrame(result["raw_scores"])
        else:
            df = extract_folder(gdir)
            ensure_same_images(df["image_name"], names)
            df = attach_scores(df, predict_scores(df, scene or None, model=model))
        ranked = rank_table(df)

        # 3) 对照选中项统计名次，真值独立于模型输入。
        gt_rank = None
        if gts:
            hit = ranked[ranked["image_name"] == gts[0]]
            gt_rank = int(hit["rank"].iloc[0]) if len(hit) else None
        if gt_rank == 1:
            hit1 += 1
        if gt_rank is not None and gt_rank <= 3:
            hit3 += 1

        n += 1
        top1 = ranked.iloc[0]
        rows.append({
            "group_id": gid,
            "scene": "、".join(f"{k}{v:.2f}" for k, v in sorted(scene.items(), key=lambda x: -x[1])[:2])
            or UNKNOWN_SCENE,
            "top1": top1["image_name"],
            "top1_score": round(float(top1["score"]), 4),
            "gt": gts[0] if gts else "",
            "gt_rank": gt_rank,
            "correct": int(gt_rank == 1),
            "method": method,
            "n_images": len(df),
        })
        print(f"{gid}: 选中 {top1['image_name']}({top1['score']:.3f})   "
              f"GT={gts[0] if gts else '未找到'} 名次 {gt_rank}  [{method}]")

    if n == 0:
        print(f"[提示] 没有可评测的图片组：{args.image_dir} 下没有找到含图片的子文件夹。")
        sys.exit(1)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    if args.save_labels:
        pd.DataFrame(label_rows).to_csv(args.save_labels, index=False, encoding="utf-8-sig")
        print(f"场景标签已存：{args.save_labels}")
    print(f"\nTop-1 {hit1}/{n} = {hit1 / n:.2f}   Top-3 {hit3}/{n} = {hit3 / n:.2f}")
    print(f"明细 -> {args.out}")


if __name__ == "__main__":
    main()
