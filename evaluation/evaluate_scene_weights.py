"""固定双视角排序头，比较组内固定融合、CLIP场景融合和可选的LLaVA场景融合。"""

import argparse
import json
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from core.clip_ranker import (
    PRESETS,
    _fit_preference_groups,
    _load_prepared_groups,
    adaptive_weights,
    group_scene_probs,
    score_images,
)
from core.llava_explainer import LLAVA_MODEL, _load_model
from core.project_paths import ROOT_DIR, TESTA_DIR
from core.ranker import SCENES
from core.scene_classifier import get_classifier
from features.image_features import rank_table
from preprocessing.prepare_candidates import prepare_candidates

LABELS = {"人像": "person", "水面": "water", "建筑": "building", "物体": "object", "森林": "forest"}
PROMPT = (
    "Classify the main photographic subject. Reply with exactly one lowercase word: "
    "person (portraits, people or athletes), water (lake, sea, boats or reflections), "
    "building (architecture or monuments), object (vehicles, machines or still life), "
    "forest (trees, fields or leafy landscapes)."
)


def llava_scene_probs(groups, device):
    """逐张计算五个类别词之间的相对概率，组内取均值。"""
    import torch

    processor, model = _load_model(LLAVA_MODEL)
    model.to(device)
    tokens = [processor.tokenizer.encode(LABELS[s], add_special_tokens=False) for s in SCENES]
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError("场景类别词必须各自对应一个token")
    indices = [ids[0] for ids in tokens]
    conversation = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": PROMPT},
    ]}]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    results = {}
    with torch.inference_mode():
        for group in groups:
            probabilities = []
            for image in group.images:
                inputs = processor(images=image, text=text, return_tensors="pt").to(model.device, model.dtype)
                output = model(**inputs, use_cache=False, logits_to_keep=1)
                logits = output.logits[0, -1, indices].float()
                probabilities.append(logits.softmax(dim=0).cpu().numpy())
            results[group.group_id] = np.mean(probabilities, axis=0)
            print(f"{group.group_id}：LLaVA已处理{len(probabilities)}张图", flush=True)
    return results


def rank_group(group, model, probs=None, *, weights=None):
    ranker = copy(model)
    if probs is not None:
        ranker.view_weights = adaptive_weights(probs)
    elif weights is not None:
        ranker.view_weights = weights
    scores, _, _ = score_images(group.images, group.embeddings, ranker, ranking_input="clip_dual_view")
    ranked = rank_table(pd.DataFrame({"image_name": group.names, "score": scores}))
    names = ranked.image_name.tolist()
    result = {"weights": list(ranker.view_weights), "top3": names[:3],
              "preferred_rank": names.index(group.preferred) + 1}
    if probs is not None:
        result["scene"] = SCENES[int(np.argmax(probs))]
        result["scene_probs"] = dict(zip(SCENES, map(float, probs)))
    return result


def compare(groups, scene_results):
    rows = []
    for held in groups:
        training = [group for group in groups if group.group_id != held.group_id]
        model = _fit_preference_groups(training, ranking_input="clip_dual_view")
        row = {"group_id": held.group_id, "n_images": len(held.names), "preferred_image": held.preferred,
               "training_groups": len(training), "training_pairs": sum(len(g.names) - 1 for g in training),
               "fixed": rank_group(held, model)}
        for method, predictions in scene_results.items():
            row[method] = rank_group(held, model, predictions[held.group_id])
        # 对照：只取本折训练组的平均权重，完全不使用留出组的场景。
        train_weights = [adaptive_weights(scene_results["clip"][g.group_id]) for g in training]
        row["train_mean"] = rank_group(held, model, weights=tuple(np.mean(train_weights, axis=0)))
        rows.append(row)
    return rows


def summarize(rows, method):
    ranks = [row[method]["preferred_rank"] for row in rows]
    return {
        "top1_hits": ranks.count(1),
        "top3_hits": sum(rank <= 3 for rank in ranks),
        "mean_rank": sum(ranks) / len(ranks),
        "changed": [r["group_id"] for r in rows if r[method]["top3"][0] != r["fixed"]["top3"][0]],
        "gained": [r["group_id"] for r in rows if r[method]["preferred_rank"] == 1 < r["fixed"]["preferred_rank"]],
        "lost": [r["group_id"] for r in rows if r["fixed"]["preferred_rank"] == 1 < r[method]["preferred_rank"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=TESTA_DIR, help="每组含一张GT选中图的A集原始目录")
    parser.add_argument("--llava", action="store_true", help="同时比较LLaVA逐图场景识别")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu", help="LLaVA推理设备")
    parser.add_argument("--out", type=Path, help="逐组对照结果的JSON路径")
    args = parser.parse_args()
    if args.out is None:
        suffix = "scene_weights" if args.llava else "clip_scene_weights"
        args.out = ROOT_DIR / "results" / f"leave_one_group_out_{suffix}.json"
    with TemporaryDirectory() as temp:
        prepared = Path(temp) / "prepared"
        prepare_candidates(args.image_dir, None, prepared)
        groups = _load_prepared_groups(prepared, dual_view=True)

    classifier = get_classifier()
    clip_probs = {}
    for group in groups:
        clip_probs[group.group_id] = group_scene_probs(classifier, group.embeddings)
    scenes = {"clip": clip_probs}
    report = {"groups": len(groups), "photos": sum(len(g.names) for g in groups),
              "presets": PRESETS, "weight_order": ["center", "full_frame", "sharpness"]}
    if args.llava:
        start = perf_counter()
        scenes["llava"] = llava_scene_probs(groups, args.device)
        report["llava"] = {"model": LLAVA_MODEL, "device": args.device, "prompt": PROMPT,
                           "seconds_including_load": round(perf_counter() - start, 2)}

    rows = compare(groups, scenes)
    report["summary"] = {method: summarize(rows, method) for method in ["fixed", *scenes, "train_mean"]}
    report["details"] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        pending = Path(staging) / "report.json"
        pending.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
        pending.replace(args.out)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
