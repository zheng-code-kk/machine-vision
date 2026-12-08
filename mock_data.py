"""生成仿真数据，只为验证代码链路是否跑通。

B 的真实 CSV 到位后请直接替换，不要用仿真数据训练最终模型。

用法：python mock_data.py --out-dir data_mock --seed 42
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS
from ranker import SCENES

BASE = {
    "sharpness": (2.30, 0.40),
    "exposure": (0.45, 0.10),
    "contrast": (0.22, 0.05),
    "saturation": (0.35, 0.09),
    "colorfulness": (0.28, 0.07),
    "saliency_ratio": (0.12, 0.035),
    "center_saliency": (0.55, 0.12),
    "edge_density": (0.12, 0.045),
    "skin_ratio": (0.03, 0.02),
    "megapixels": (2.00, 0.45),
    "clipping_ratio": (0.03, 0.02),
}

SCENE_SHIFT = {
    "人像": {"skin_ratio": (0.18, 0.06), "center_saliency": (0.66, 0.10)},
    "风景": {"colorfulness": (0.34, 0.07), "saturation": (0.42, 0.09), "center_saliency": (0.45, 0.12)},
    "建筑": {"edge_density": (0.20, 0.05), "contrast": (0.26, 0.05), "colorfulness": (0.18, 0.05)},
    "街拍": {"edge_density": (0.16, 0.05), "skin_ratio": (0.08, 0.04)},
    "弱光": {"exposure": (0.20, 0.05), "clipping_ratio": (0.07, 0.03), "contrast": (0.26, 0.06)},
}

UTILITY = {
    "人像": {"skin_ratio": 4.5, "center_saliency": 1.2, "sharpness": 1.0, "exposure": 1.5},
    "风景": {"sharpness": 1.6, "contrast": 1.2, "colorfulness": 1.4, "saliency_ratio": 0.8},
    "建筑": {"edge_density": 1.6, "sharpness": 1.2, "contrast": 1.0, "saturation": -0.6},
    "街拍": {"edge_density": 1.0, "contrast": 0.9, "saturation": 0.7, "center_saliency": 0.6},
    "弱光": {"sharpness": 2.0, "clipping_ratio": -2.5, "contrast": 1.0, "exposure": 0.8},
}


def gen_group(rng, scene, gid, n_img):
    gid_offset = {k: rng.normal(0, 0.6) for k in FEATURE_COLUMNS}
    rows = []
    for i in range(1, n_img + 1):
        rec = {"group_id": gid, "image_name": f"{i:02d}.png"}
        for f in FEATURE_COLUMNS:
            mu, sd = SCENE_SHIFT.get(scene, {}).get(f, BASE[f])
            rec[f] = float(rng.normal(mu, sd) + gid_offset[f] * sd * 0.3)
        rows.append(rec)

    df = pd.DataFrame(rows)
    z = (df[FEATURE_COLUMNS] - df[FEATURE_COLUMNS].mean()) / (df[FEATURE_COLUMNS].std() + 1e-9)
    util = sum(w * z[f] for f, w in UTILITY[scene].items()) + rng.normal(0, 0.35, len(df))
    df.loc[int(np.argmax(util)), "image_name"] = "GT.jpg"
    df["_gt"] = df["image_name"] == "GT.jpg"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data_mock")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--groups", type=int, default=15)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    feats, labels, pairs = [], [], []
    for g in range(1, args.groups + 1):
        scene = SCENES[(g - 1) % len(SCENES)]
        gid = f"train_group_{g:02d}"
        n_img = int(rng.integers(4, 9))
        df = gen_group(rng, scene, gid, n_img)
        labels.append({"group_id": gid, "scene": scene})
        gt = df.loc[df["_gt"], "image_name"].iloc[0]
        for name in df.loc[~df["_gt"], "image_name"]:
            pairs.append({"group_id": gid, "winner": gt, "loser": name, "label": 1})
        feats.append(df.drop(columns=["_gt"]))

    feats_df = pd.concat(feats, ignore_index=True)
    feats_df.to_csv(os.path.join(args.out_dir, "train_features.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(os.path.join(args.out_dir, "train_pairs.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(labels).to_csv(os.path.join(args.out_dir, "train_scene_labels.csv"), index=False, encoding="utf-8-sig")

    print(f"仿真数据 -> {args.out_dir}")
    print(f"  {args.groups} 组 / {len(feats_df)} 张图 / {len(pairs)} 条偏好对")


if __name__ == "__main__":
    main()