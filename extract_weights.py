"""把训练好的模型“拆开看”：每个场景到底看重哪些特征。

产出 feature_weights.png（报告里证明“学到了分场景偏好”的证据）+ 控制台权重表。

用法：python extract_weights.py --model rank_model.pkl --out feature_weights.png
"""
from __future__ import annotations

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from project_paths import LEGACY_MODEL_PATH, ROOT_DIR
from ranker import SceneConditionalRanker

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(LEGACY_MODEL_PATH))
    ap.add_argument("--out", default=str(ROOT_DIR / "feature_weights.png"))
    args = ap.parse_args()

    model = SceneConditionalRanker.load(args.model)
    W = model.effective_weights()          # (场景数, 特征数)
    feats = model.feature_names
    scenes = model.scene_names
    if W.shape[1] != len(feats):
        raise ValueError("模型特征维度与特征名数量不一致")

    Wt = W.T                         # (特征数, 场景数)
    scale = np.abs(W).max() + 1e-9

    fig = plt.figure(figsize=(17, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(Wt, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_xticks(range(len(scenes)))
    ax.set_xticklabels(scenes, fontsize=12)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontsize=10)
    for i in range(Wt.shape[0]):
        for j in range(Wt.shape[1]):
            ax.text(j, i, f"{Wt[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(Wt[i, j]) > 0.55 * scale else "black")
    ax.set_title("各场景下的特征权重（标准化后）", fontsize=13, pad=12)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

    disc = W.std(axis=0)
    top_idx = np.argsort(-disc)[:5]
    ax2 = fig.add_subplot(gs[0, 1])
    height = 0.16
    y = np.arange(len(top_idx))
    colors = plt.cm.tab10(np.linspace(0, 1, len(scenes)))
    for k, s in enumerate(scenes):
        ax2.barh(y + (k - 2) * height, W[k, top_idx], height=height,
                 label=s, color=colors[k], alpha=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([feats[i] for i in top_idx], fontsize=10)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.set_xlabel("权重", fontsize=11)
    ax2.set_title("区分度最高的5个特征在各场景中的权重", fontsize=13, pad=12)
    ax2.legend(fontsize=9, ncol=1, loc="lower right", framealpha=0.9)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.suptitle("智能选片模型：分场景特征权重分析", fontsize=15, y=0.98)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"已保存 {args.out}")

    print("\n每个场景最看重的 3 个特征：")
    for k, s in enumerate(scenes):
        order = np.argsort(-W[k])[:3]
        print(f"  {s}: " + "、".join(f"{feats[i]}({W[k, i]:.2f})" for i in order))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
