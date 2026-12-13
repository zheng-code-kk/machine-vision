"""A集自检。默认输出汇总和明细，--summary-only只输出汇总。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from features import find_gt, image_groups
from pipeline import get_ranker, run_pipeline
from prepare_candidates import load_preferences, preferred_candidate
from project_paths import MODEL_PATH, TESTA_DIR
from ranker import CLIP_RANKING_INPUTS, SCENES
from scene_classifier import SCENE_METHODS, SCENE_SCHEMA, UNKNOWN_SCENE, get_scene_probs, probs_to_scene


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
        if r["group_id"] in labels:
            raise ValueError(f"{path}包含重复场景标注")
        labels[r["group_id"]] = soft or ({scene: 1.0} if scene != UNKNOWN_SCENE else {})
    print(f"复用场景标签：{path}（{len(labels)}组）")
    return labels


def evaluate_testA(model_path=MODEL_PATH, *, image_dir=TESTA_DIR, method="auto", labels=None,
                   preferences=None, prepared=False, max_per_group=6, summary_only=False):
    """共享一套选片、真值匹配和汇总逻辑。未标注的组只输出预测。"""
    if method in ("global", "heuristic") and labels is not None:
        raise ValueError("--method global与--labels不可同时使用")
    model_path = Path(model_path).resolve()
    model = get_ranker(model_path)
    use_clip = getattr(model, "ranking_input", None) in CLIP_RANKING_INPUTS
    if Path(image_dir).resolve() == TESTA_DIR and model_path == MODEL_PATH:
        print("全部testA已用于训练，以下仅供自检。留一组交叉验证请使用clip_ranker.py。")
    rows, label_rows = [], []
    for group, names in image_groups(image_dir):
        if not names:
            continue
        gid = group.name
        if preferences is not None:
            gt = preferred_candidate(gid, names, preferences)
        else:
            matches = find_gt(names)
            if len(matches) > 1:
                raise ValueError(f"{gid}包含多个GT文件：{matches}")
            gt = matches[0] if matches else None

        if labels is not None and gid in labels:
            override = labels[gid]
            used = "reused" if override else "global"
        elif method in ("global", "heuristic"):
            override, used = {}, "global"
        elif use_clip:
            override, used = None, "clip"
        else:
            paths = [str(group / name) for name in names[:max_per_group]]
            probs, used = get_scene_probs(paths, method=method)
            override = probs_to_scene(probs)

        result = run_pipeline(str(group), model_path=model_path, prepared=prepared,
                              llava_model=None, scene_override=override)
        if "error" in result:
            raise ValueError(f"{gid}评测失败：{result['error']}")
        scene = result["scene_probs"]
        ranked = result["raw_scores"]
        rank = next((i for i, item in enumerate(ranked, 1) if item["image_name"] == gt), None)
        if gt and rank is None:
            raise ValueError(f"{gid}的GT未参与排序")
        ordered = sorted(scene.items(), key=lambda item: -item[1])
        label_rows.append({
            "group_id": gid, "scene": result["scene"], "method": used,
            "soft_label": ";".join(f"{k}{v:.12g}" for k, v in ordered),
            "scene_schema": SCENE_SCHEMA,
        })
        first = ranked[0]
        rows.append({
            "group_id": gid, "scene": "、".join(f"{k}{v:.2f}" for k, v in ordered[:2]) or UNKNOWN_SCENE,
            "top1": first["image_name"], "top1_score": round(first["score"], 4),
            "gt": gt or "", "gt_rank": rank, "correct": int(rank == 1) if gt else None,
            "method": used, "n_images": len(ranked), **result.get("view_weights", {}),
        })
        if not summary_only:
            print(f"{gid}：选中{first['image_name']}，GT名次{rank or '未标注'}，场景方法{used}")

    if not rows:
        raise ValueError(f"{image_dir}没有有效拍摄组")
    ranks = [row["gt_rank"] for row in rows if row["gt_rank"] is not None]
    print(f"共{len(rows)}组，有效标注{len(ranks)}组")
    if ranks:
        for k in (1, 3):
            hits = sum(rank <= k for rank in ranks)
            print(f"Top-{k}：{hits}/{len(ranks)}（{hits / len(ranks):.2%}）")
    return pd.DataFrame(rows), pd.DataFrame(label_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-dir", default=str(TESTA_DIR))
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--method", choices=SCENE_METHODS, default="auto")
    ap.add_argument("--labels", default="", help="复用已算好的场景标签CSV")
    ap.add_argument("--preferences", type=Path, help="从选中图清单读取真值")
    ap.add_argument("--prepared", action="store_true", help="CLIP候选模型的输入已统一导出")
    ap.add_argument("--save-labels", default="", help="把本次场景结果存成 CSV，供下次 --labels 复用")
    ap.add_argument("--out", default="eval_testA.csv")
    ap.add_argument("--max-per-group", type=int, default=6, help="旧手工模型每组用于场景投票的图片数")
    ap.add_argument("--summary-only", action="store_true", help="跳过逐组明细和预测CSV")
    args = ap.parse_args()
    if args.max_per_group < 1:
        ap.error("--max-per-group必须大于零")
    try:
        results, labels = evaluate_testA(
            args.model, image_dir=args.image_dir, method=args.method, prepared=args.prepared,
            labels=_load_labels(args.labels) if args.labels else None,
            preferences=load_preferences(args.preferences) if args.preferences else None,
            max_per_group=args.max_per_group, summary_only=args.summary_only,
        )
        if not args.summary_only:
            results.to_csv(args.out, index=False, encoding="utf-8-sig")
            print(f"明细已保存到{args.out}")
        if args.save_labels:
            labels.to_csv(args.save_labels, index=False, encoding="utf-8-sig")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
