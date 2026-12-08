"""场景识别：CLIP 零样本 + 组级投票，输出软标签。

用法：
    python scene_classifier.py --image-dir testA --out scene_labels_testA.csv
    python scene_classifier.py --image-dir testA --method heuristic   # 无网络/无 torch 时的兜底

输出列：group_id, scene, confidence, soft_label, method, n_images
    soft_label 形如 "风景0.78;街拍0.15"，下游可以直接当软标签用。

注意：场景识别是零样本推理，不参与训练，也不看任何人工标签。
"""
from __future__ import annotations

import argparse
import os
import pickle

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd

from features import extract_features, is_image
from ranker import SCENES, canonical_scene

PROMPTS = {
    "人像": [
        "a close-up portrait of a person's face",
        "a photo of one person posing, upper body visible",
        "a photo of a group of people standing together",
        "a photo of a person wearing clothes in front of the camera",
    ],
    "风景": [
        "a wide landscape photo of sky, water and trees",
        "a photo of mountains, a lake, a forest or flowers",
        "a photo of a seascape with a boat on the water",
        "an outdoor nature scene with no people",
    ],
    "建筑": [
        "a photo of a building facade with windows and walls",
        "a photo of a temple, dome or monument",
        "a photo of a bridge or a modern city building",
    ],
    "街拍": [
        "street photography of pedestrians walking on a city street",
        "a photo of a busy road with cars and shops",
        "a candid urban snapshot taken on the sidewalk",
    ],
    "弱光": [
        "a photo taken at night, very dark with few lights",
        "a dim indoor photo with heavy shadows",
        "a night scene lit only by artificial lights",
    ],
}

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")  # 保留给旧代码引用，实际判定一律走 is_image()


def list_groups(root: str, exclude_gt: bool = False):
    """每组 -> (group_id, 图片文件名列表)。图片判定复用 features.is_image，大小写无关。"""
    subdirs = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    if subdirs:
        out = []
        for d in subdirs:
            files = [f for f in sorted(os.listdir(os.path.join(root, d))) if is_image(f)]
            if exclude_gt:
                files = [f for f in files if f.lower() != "gt" + os.path.splitext(f)[1].lower()]
            out.append((d, files))
        return out
    files = [f for f in sorted(os.listdir(root)) if is_image(f)]
    return [(os.path.basename(os.path.abspath(root)), files)]


class ClipSceneClassifier:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.prompt_embeds, self.prompt_owner = self._encode_prompts()

    def _as_tensor(self, out):
        """兼容不同 transformers 版本：张量 / ModelOutput / tuple 都能取到 embedding。"""
        torch = self.torch
        if torch.is_tensor(out):
            return out
        for name in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
            v = getattr(out, name, None)
            if torch.is_tensor(v):
                return v
        if isinstance(out, (list, tuple)) and torch.is_tensor(out[0]):
            return out[0]
        raise TypeError(f"无法从 {type(out)} 取出 embedding")

    def _normalize(self, x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _encode_prompts(self):
        """把每个类别的 prompt 全部编码，按类别求 logit 均值（比先平均 embedding 更稳）。"""
        import numpy as np
        texts, owner = [], []
        for k, scene in enumerate(SCENES):
            for t in PROMPTS[scene]:
                texts.append(t)
                owner.append(k)
        with self.torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            embeds = self._normalize(self._as_tensor(self.model.get_text_features(**inputs)))
        return embeds, np.asarray(owner)

    def image_probs(self, paths):
        import numpy as np
        from PIL import Image
        torch = self.torch
        imgs = [Image.open(p).convert("RGB") for p in paths]
        with torch.no_grad():
            inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
            f = self._normalize(self._as_tensor(self.model.get_image_features(**inputs)))
            logits = (100.0 * f @ self.prompt_embeds.T).cpu().numpy()
            cls_logits = np.stack([logits[:, self.prompt_owner == k].mean(axis=1)
                                   for k in range(len(SCENES))], axis=1)
            cls_logits -= cls_logits.max(axis=1, keepdims=True)
            probs = np.exp(cls_logits)
            probs /= probs.sum(axis=1, keepdims=True)
        return probs


_MODEL_CACHE: dict = {}
_MODEL_FAILED: set = set()  # 加载失败过的模型，之后直接走启发式，不每组重试

# 单图概率缓存：同一张图（内容没变）不重复推理。
# 键里带模型名 + 文件修改时间 + 大小，图片或模型一变就自动失效。
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
_CACHE_FILE = os.path.join(_CACHE_DIR, "scene_probs.pkl")
_PROB_CACHE: dict | None = None


def _load_cache() -> dict:
    global _PROB_CACHE
    if _PROB_CACHE is None:
        try:
            with open(_CACHE_FILE, "rb") as f:
                _PROB_CACHE = pickle.load(f)
        except Exception:
            _PROB_CACHE = {}
    return _PROB_CACHE


def _save_cache() -> None:
    try:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        tmp = _CACHE_FILE + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(_PROB_CACHE, f)
        os.replace(tmp, _CACHE_FILE)
    except Exception:
        pass  # 缓存写不进去不影响主流程


def _cache_key(model_name: str, path: str):
    st = os.stat(path)
    return (model_name, os.path.abspath(path), int(st.st_mtime), st.st_size)


def get_classifier(model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
    """全局只加载一次 CLIP。原来每评一组 new 一次，等于反复读 600MB 权重。"""
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = ClipSceneClassifier(model_name, device)
    return _MODEL_CACHE[key]


def probs_to_scene(probs) -> dict:
    """概率向量 -> {"人像":0.1,"风景":0.8,...} 软标签字典。"""
    return {s: float(p) for s, p in zip(SCENES, np.asarray(probs).ravel())}


def get_scene_probs(paths, method: str = "auto", model_name: str = "openai/clip-vit-base-patch32",
                    device: str = "cpu", use_cache: bool = True):
    """一组图的场景概率，返回 (probs, method)。

    method="auto"：能加载 CLIP 就用 CLIP，失败自动退化为启发式；
    没装 torch / 没网也不会让整条流水线崩掉。
    同一张图（路径/时间/大小未变）走缓存，不重复推理。
    """
    paths = list(paths)
    if not paths:
        raise ValueError("get_scene_probs 收到空图片列表")

    if method in ("auto", "clip"):
        if (model_name, device) in _MODEL_FAILED and method == "auto":
            method = "heuristic"
        else:
            try:
                # 先查缓存：全部命中时连模型都不必加载（省 600MB 读取和 10 秒）
                if use_cache:
                    cache = _load_cache()
                    keys = [_cache_key(model_name, p) for p in paths]
                    miss = [i for i, k in enumerate(keys) if k not in cache]
                    if not miss:
                        return np.vstack([cache[k] for k in keys]).mean(axis=0), "clip"
                else:
                    keys, miss = [], list(range(len(paths)))

                clf = get_classifier(model_name, device)
                if not use_cache:
                    return clf.image_probs(paths).mean(axis=0), "clip"

                probs_miss = clf.image_probs([paths[i] for i in miss])
                for j, i in enumerate(miss):
                    cache[keys[i]] = probs_miss[j]
                _save_cache()
                return np.vstack([cache[k] for k in keys]).mean(axis=0), "clip"
            except Exception as e:
                _MODEL_FAILED.add((model_name, device))
                if method == "clip":
                    raise
                print(f"[警告] CLIP 不可用（{type(e).__name__}: {e}），改用启发式分类器")

    probs = np.mean([heuristic_probs(extract_features(p)) for p in paths], axis=0)
    return probs, "heuristic"


def classify_folder(image_dir: str, method: str = "auto", max_per_group: int = 6,
                    use_cache: bool = True) -> pd.DataFrame:
    """对 image_dir 下每个子文件夹做场景识别，返回带 soft_label 的 DataFrame。"""
    rows = []
    for gid, files in list_groups(image_dir, exclude_gt=True):
        if not files:
            continue
        sample = files[:max_per_group]
        paths = [os.path.join(image_dir, gid, f) for f in sample]
        if not os.path.isdir(os.path.join(image_dir, gid)):
            paths = [os.path.join(image_dir, f) for f in sample]
        probs, used = get_scene_probs(paths, method=method, use_cache=use_cache)
        top = int(np.argmax(probs))
        rows.append({
            "group_id": gid,
            "scene": SCENES[top],
            "confidence": round(float(probs[top]), 4),
            "soft_label": format_soft(probs),
            "method": used,
            "n_images": len(sample),
        })
    return pd.DataFrame(rows)


def heuristic_probs(feat: dict) -> np.ndarray:
    skin = feat.get("skin_ratio", 0.0)
    bright = feat.get("exposure", 0.5)
    edge = feat.get("edge_density", 0.1)
    color = feat.get("colorfulness", 0.3)
    contrast = feat.get("contrast", 0.2)

    scores = np.array([
        6.0 * skin,
        2.2 * color + 1.5 * max(0.0, bright - 0.35) + 1.0 * (1.0 - edge),
        3.2 * edge + 0.9 * (1.0 - color) + 0.6 * contrast,
        2.0 * edge + 1.0 * skin + 0.5 * contrast,
        5.0 * max(0.0, 0.35 - bright),
    ], dtype=np.float64)
    scores = scores / (scores.std() + 1e-6)
    exp = np.exp(scores * 1.4 - 1.4 * scores.max())
    return exp / exp.sum()


def format_soft(probs: np.ndarray, thr: float = 0.10) -> str:
    order = np.argsort(-probs)
    parts = [f"{SCENES[i]}{probs[i]:.2f}" for i in order if probs[i] >= thr]
    return ";".join(parts) if parts else f"{SCENES[order[0]]}{probs[order[0]]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default="scene_labels.csv")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--method", choices=["auto", "clip", "heuristic"], default="auto")
    ap.add_argument("--max-per-group", type=int, default=6, help="每组最多取几张图投票，控制耗时")
    ap.add_argument("--no-cache", action="store_true", help="忽略单图概率缓存，强制重新推理")
    args = ap.parse_args()

    groups = list_groups(args.image_dir, exclude_gt=True)

    rows = []
    for gid, files in groups:
        if not files:
            continue
        sample = files[: args.max_per_group]
        gdir = os.path.join(args.image_dir, gid)
        if not os.path.isdir(gdir):
            gdir = args.image_dir
        paths = [os.path.join(gdir, f) for f in sample]
        probs, used = get_scene_probs(paths, method=args.method, model_name=args.model,
                                      use_cache=not args.no_cache)

        top = int(np.argmax(probs))
        rows.append({
            "group_id": gid,
            "scene": SCENES[top],
            "confidence": round(float(probs[top]), 4),
            "soft_label": format_soft(probs),
            "method": used,
            "n_images": len(sample),
        })
        print(f"{gid}: {SCENES[top]} {probs[top]:.2f}  ({format_soft(probs)})  [{used}]")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n{len(df)} 组 -> {args.out}")
    print(df["scene"].value_counts().to_string())


if __name__ == "__main__":
    main()