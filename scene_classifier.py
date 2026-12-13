"""场景识别：CLIP 零样本 + 组级投票，输出软标签。

用法：
    python scene_classifier.py --image-dir testA --out scene_labels_testA.csv
    python scene_classifier.py --image-dir testA --method global   # 跳过场景识别

输出列：group_id, scene, confidence, soft_label, method, n_images, scene_schema
    soft_label 形如 "森林0.78;水面0.15"，下游可以直接当软标签用。

注意：场景识别是零样本推理，不参与训练，也不看任何人工标签。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from functools import cached_property

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd

from features import is_image
from ranker import SCENES

PROMPTS = {
    "人像": [
        "a close-up portrait of a person's face",
        "a photo of one person posing",
        "a photo of people standing together",
    ],
    "水面": [
        "a wide landscape photo of water, lake or sea",
        "a photo of a boat or ship on the water",
        "a reflection of the sky on the water",
    ],
    "建筑": [
        "a photo of a building facade with windows",
        "a photo of a temple, dome or monument",
        "a photo of a modern city building",
    ],
    "物体": [
        "a close-up photo of an object, like a plane or car",
        "a still life photo of a specific item",
        "a photo of a machine or vehicle",
    ],
    "森林": [
        "a photo of trees, a forest or woods",
        "an outdoor nature scene with lots of leaves",
        "a photo of a grassy field or path in nature",
    ],
}

SCENE_SCHEMA = hashlib.sha256(
    json.dumps([(scene, PROMPTS[scene]) for scene in SCENES], ensure_ascii=False).encode("utf-8")
).hexdigest()
SCENE_METHODS = ("auto", "clip", "global", "heuristic")  # 保留旧参数heuristic作为global的别名
UNKNOWN_SCENE = "未知"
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
        self.model_name = model_name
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

    @cached_property
    def pil_processor(self):
        # 双视角训练和推理都使用同一PIL预处理，避免环境中安装torchvision后切换后端。
        from transformers import CLIPProcessor, __version__
        options = {"backend": "pil"} if int(__version__.split(".")[0]) >= 5 else {"use_fast": False}
        return CLIPProcessor.from_pretrained(self.model_name, **options)

    def encode_images(self, images, *, processor=None):
        torch = self.torch
        if processor is None:
            processor = self.processor
        batches = []
        with torch.no_grad():
            for start in range(0, len(images), 8):
                inputs = processor(images=images[start:start + 8], return_tensors="pt").to(self.device)
                batches.append(self._normalize(self._as_tensor(self.model.get_image_features(**inputs))))
        return torch.cat(batches)

    def probabilities_from_embeddings(self, embeddings):
        logits = (100.0 * embeddings @ self.prompt_embeds.T).cpu().numpy()
        cls_logits = np.stack([logits[:, self.prompt_owner == k].mean(axis=1)
                               for k in range(len(SCENES))], axis=1)
        cls_logits -= cls_logits.max(axis=1, keepdims=True)
        probs = np.exp(cls_logits)
        return probs / probs.sum(axis=1, keepdims=True)

    def image_probs(self, paths):
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        return self.probabilities_from_embeddings(self.encode_images(images))


_MODEL_CACHE: dict = {}
_MODEL_FAILED: set = set()  # 加载失败后直接使用全局权重，避免每组重试

# 单图概率缓存：同一张图（内容没变）不重复推理。
# 场景名称、顺序或提示词变化时，旧概率失效。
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
    return (SCENE_SCHEMA, model_name, os.path.abspath(path), st.st_mtime_ns, st.st_size)


def get_classifier(model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
    """全局只加载一次 CLIP。原来每评一组 new 一次，等于反复读 600MB 权重。"""
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = ClipSceneClassifier(model_name, device)
    return _MODEL_CACHE[key]


def probs_to_scene(probs) -> dict:
    """将概率向量转为场景软标签。空字典表示没有可用的场景信息。"""
    return {scene: float(prob) for scene, prob in zip(SCENES, np.asarray(probs).ravel()) if prob > 0}


def get_scene_probs(paths, method: str = "auto", model_name: str = "openai/clip-vit-base-patch32",
                    device: str = "cpu", use_cache: bool = True):
    """一组图的场景概率，返回 (probs, method)。

    method="auto"时优先使用CLIP，失败后返回全零向量并标记global。
    图片及场景定义不变时复用缓存。
    """
    paths = list(paths)
    if not paths:
        raise ValueError("get_scene_probs 收到空图片列表")

    if method == "clip" or (method == "auto" and (model_name, device) not in _MODEL_FAILED):
        try:
            if not use_cache:
                return get_classifier(model_name, device).image_probs(paths).mean(axis=0), "clip"

            cache = _load_cache()
            keys = [_cache_key(model_name, path) for path in paths]
            missing = [i for i, key in enumerate(keys) if key not in cache]
            if missing:
                classifier = get_classifier(model_name, device)
                probs = classifier.image_probs([paths[i] for i in missing])
                for i, row in zip(missing, probs):
                    cache[keys[i]] = row
                _save_cache()
            return np.vstack([cache[key] for key in keys]).mean(axis=0), "clip"
        except Exception as exc:
            _MODEL_FAILED.add((model_name, device))
            if method == "clip":
                raise
            print(f"[警告] CLIP不可用（{type(exc).__name__}: {exc}），使用全局排序权重。")

    return np.zeros(len(SCENES), dtype=np.float64), "global"


def classify_folder(image_dir: str, method: str = "auto", max_per_group: int = 6,
                    use_cache: bool = True, *, model_name: str = "openai/clip-vit-base-patch32") -> pd.DataFrame:
    """对 image_dir 下每个子文件夹做场景识别，返回带 soft_label 的 DataFrame。"""
    rows = []
    for gid, files in list_groups(image_dir, exclude_gt=True):
        if not files:
            continue
        sample = files[:max_per_group]
        paths = [os.path.join(image_dir, gid, f) for f in sample]
        if not os.path.isdir(os.path.join(image_dir, gid)):
            paths = [os.path.join(image_dir, f) for f in sample]
        probs, used = get_scene_probs(paths, method=method, model_name=model_name, use_cache=use_cache)
        scene = probs_to_scene(probs)
        rows.append({
            "group_id": gid,
            "scene": max(scene, key=scene.get, default=UNKNOWN_SCENE),
            "confidence": round(max(scene.values(), default=0.0), 4),
            "soft_label": format_soft(probs),
            "method": used,
            "n_images": len(sample),
            "scene_schema": SCENE_SCHEMA,
        })
    return pd.DataFrame(rows)


def format_soft(probs: np.ndarray, thr: float = 0.10) -> str:
    if not np.any(probs > 0):
        return ""
    order = np.argsort(-probs)
    parts = [f"{SCENES[i]}{probs[i]:.2f}" for i in order if probs[i] >= thr]
    return ";".join(parts) if parts else f"{SCENES[order[0]]}{probs[order[0]]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default="scene_labels.csv")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--method", choices=SCENE_METHODS, default="auto")
    ap.add_argument("--max-per-group", type=int, default=6, help="每组最多取几张图投票，控制耗时")
    ap.add_argument("--no-cache", action="store_true", help="忽略单图概率缓存，强制重新推理")
    args = ap.parse_args()

    df = classify_folder(args.image_dir, method=args.method, max_per_group=args.max_per_group,
                         use_cache=not args.no_cache, model_name=args.model)
    for row in df.itertuples():
        print(f"{row.group_id}: {row.scene} {row.confidence:.2f}  ({row.soft_label})  [{row.method}]")
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n{len(df)} 组 -> {args.out}")
    if not df.empty:
        print(df["scene"].value_counts().to_string())


if __name__ == "__main__":
    main()
