"""场景条件化偏好排序模型。

对外接口（重要，C 的 pipeline 直接调用）：
    from ranker import load_model, predict_scores
    model = load_model()
    scores = predict_scores(features_df, scene_type, model=model)
        features_df : DataFrame，一行为一张图，列名与训练时一致（id 列会被忽略）
        scene_type  : "森林"、{"森林":0.8,"水面":0.2}，或仅使用全局权重时传 None
        返回        : np.ndarray，长度 = 行数，分数越高越值得选

模型形式：
    score(x) = x · (w_global + Σ_s p_s · w_s)
    p_s 为场景概率（软标签），w_s 为该场景的专属权重偏置，
    因此同一张图在不同场景下得分不同——这就是"分场景偏好"。
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from project_paths import LEGACY_MODEL_PATH

SCENES: List[str] = ["人像", "水面", "建筑", "物体", "森林"]
DUAL_VIEW_INPUTS = {"clip_dual_view", "clip_scene_adaptive"}
EXPERIMENT_INPUTS = {"clip", "clip_full", "clip_composition", "clip_edge_clutter", "clip_motion_blur", "clip_tilt"}
CLIP_RANKING_INPUTS = DUAL_VIEW_INPUTS | EXPERIMENT_INPUTS | {"clip_motion_tilt"}

SCENE_ALIASES: Dict[str, str] = {
    # 人像类
    "人像": "人像", "人物": "人像", "肖像": "人像", "portrait": "人像", "people": "人像", "person": "人像",
    # 水面类
    "水面": "水面", "水景": "水面", "湖泊": "水面", "大海": "水面", "water": "水面", "lake": "水面", "sea": "水面", "boat": "水面",
    # 建筑类
    "建筑": "建筑", "architecture": "建筑", "building": "建筑",
    # 物体类
    "物体": "物体", "静物": "物体", "特写": "物体", "object": "物体", "thing": "物体",
    # 森林类
    "森林": "森林", "树林": "森林", "自然": "森林", "风景": "森林", "forest": "森林", "nature": "森林", "landscape": "森林",
}

ID_COLUMNS = {"group_id", "image_name", "id", "path", "filename", "scene", "label"}
NON_RANKING_COLUMNS = ID_COLUMNS | {"megapixels"}


def ranking_feature_columns(columns: Iterable[str]) -> List[str]:
    """保留排序特征，排除标识列和可能泄露真值的导出分辨率。"""
    return [column for column in columns if column not in NON_RANKING_COLUMNS]


def canonical_scene(name: str) -> str:
    key = str(name).strip().lower()
    if key in SCENE_ALIASES:
        return SCENE_ALIASES[key]
    for k, v in SCENE_ALIASES.items():
        if k in key:
            return v
    return SCENES[0]


def scene_vector(scene_type) -> np.ndarray:
    """把场景描述转成概率向量。字符串 -> one-hot；dict/list -> 归一化概率。"""
    if isinstance(scene_type, str):
        vec = np.zeros(len(SCENES), dtype=np.float64)
        vec[SCENES.index(canonical_scene(scene_type))] = 1.0
        return vec
    if isinstance(scene_type, dict):
        vec = np.zeros(len(SCENES), dtype=np.float64)
        for k, v in scene_type.items():
            vec[SCENES.index(canonical_scene(k))] += float(v)
    else:
        arr = np.asarray(scene_type, dtype=np.float64).ravel()
        if arr.size != len(SCENES):
            raise ValueError(f"场景向量长度应为 {len(SCENES)}，收到 {arr.size}")
        vec = arr.copy()
    vec = np.clip(vec, 0, None)
    s = vec.sum()
    return vec / s if s > 0 else np.full(len(SCENES), 1.0 / len(SCENES))


class SceneConditionalRanker:
    def __init__(self, l2: float = 0.30, lr: float = 0.05, epochs: int = 800, seed: int = 42):
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.feature_names: Optional[List[str]] = None
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.w_global: Optional[np.ndarray] = None
        self.w_scene: Optional[np.ndarray] = None
        self.history: List[float] = []

    # ---------- 数据准备 ----------
    def _matrix(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.feature_names is None:
                return X[ranking_feature_columns(X.columns)].to_numpy(dtype=np.float64)
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                raise ValueError(f"特征表缺少列：{missing}。训练用的特征是 {self.feature_names}")
            return X[self.feature_names].to_numpy(dtype=np.float64)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def _scene_matrix(self, scene, n: int) -> np.ndarray:
        if scene is None:
            return np.zeros((n, len(SCENES)))
        if isinstance(scene, np.ndarray):
            if scene.ndim == 2:
                return np.vstack([scene_vector(r) for r in scene])
            scene = scene.tolist()
        # 逐行给出（每行一个场景名 / 软标签 dict / 概率向量）
        if isinstance(scene, (list, tuple)) and any(isinstance(s, (str, dict)) for s in scene):
            if len(scene) == 1:
                return np.tile(scene_vector(scene[0]), (n, 1))
            if len(scene) != n:
                raise ValueError(f"逐行场景标注数量 {len(scene)} 与图片数 {n} 不一致")
            return np.vstack([scene_vector(s) for s in scene])
        # 整组共用一个场景
        return np.tile(scene_vector(scene), (n, 1))

    # ---------- 训练 ----------
    def fit(self, X, scene, win: Sequence[int], lose: Sequence[int]):
        self.scene_names = tuple(SCENES)
        self.feature_names = ranking_feature_columns(X.columns) if isinstance(X, pd.DataFrame) else None
        Xm = self._matrix(X)
        n, d = Xm.shape
        if self.feature_names is None:
            self.feature_names = [f"f{i}" for i in range(d)]
        self.mean = Xm.mean(axis=0)
        self.std = Xm.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        Z = (Xm - self.mean) / self.std

        # CLIP排序头在组级融合时处理场景，训练时只拟合全局参数。
        P = None if scene is None else self._scene_matrix(scene, n)
        if P is not None and P.shape[0] != n:
            raise ValueError("场景矩阵行数与图片数量不一致")

        win = np.asarray(win, dtype=np.int64)
        lose = np.asarray(lose, dtype=np.int64)

        w_g = np.zeros(d)
        W_s = None if P is None else np.zeros((len(SCENES), d))
        m_g, v_g = np.zeros(d), np.zeros(d)
        if P is not None:
            m_s, v_s = np.zeros_like(W_s), np.zeros_like(W_s)
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.history = []

        for ep in range(1, self.epochs + 1):
            if P is None:
                s = np.einsum("nd,d->n", Z, w_g)
            else:
                s = np.einsum("nd,nd->n", Z, w_g[None, :] + P @ W_s)
            margin = s[win] - s[lose]
            loss_pair = np.logaddexp(0.0, -margin).mean()
            reg = 0.5 * self.l2 * (w_g @ w_g + (0 if W_s is None else (W_s * W_s).sum()))
            loss = loss_pair + reg
            self.history.append(float(loss))

            coef = np.zeros(n)
            g = -1.0 / (1.0 + np.exp(margin)) / len(win)
            np.add.at(coef, win, g)
            np.add.at(coef, lose, -g)
            dW_g = coef @ Z + self.l2 * w_g

            m_g = b1 * m_g + (1 - b1) * dW_g
            v_g = b2 * v_g + (1 - b2) * dW_g ** 2
            w_g -= self.lr * (m_g / (1 - b1 ** ep)) / (np.sqrt(v_g / (1 - b2 ** ep)) + eps)

            if P is None:
                continue
            dW_s = (coef[:, None] * P).T @ Z + self.l2 * W_s
            m_s = b1 * m_s + (1 - b1) * dW_s
            v_s = b2 * v_s + (1 - b2) * dW_s ** 2
            W_s -= self.lr * (m_s / (1 - b1 ** ep)) / (np.sqrt(v_s / (1 - b2 ** ep)) + eps)

        self.w_global, self.w_scene = w_g, W_s
        return self

    # ---------- 推理 ----------
    def predict_scores(self, X, scene) -> np.ndarray:
        if self.w_global is None:
            raise RuntimeError("模型尚未训练或未加载")
        Xm = self._matrix(X)
        Z = (Xm - self.mean) / self.std
        if scene is None or self.w_scene is None:
            return np.einsum("nd,d->n", Z, self.w_global)
        P = self._scene_matrix(scene, Z.shape[0])
        eff = self.w_global[None, :] + P @ self.w_scene
        return np.einsum("nd,nd->n", Z, eff)

    def pairwise_accuracy(self, X, scene, win, lose) -> float:
        s = self.predict_scores(X, scene)
        return float((s[np.asarray(win)] > s[np.asarray(lose)]).mean())

    def effective_weights(self) -> np.ndarray:
        """每个场景的实际权重矩阵 (场景数, 特征数)，用于画权重图。"""
        if self.w_scene is None:
            return np.tile(self.w_global, (len(SCENES), 1))
        return self.w_global[None, :] + self.w_scene

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "SceneConditionalRanker":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, SceneConditionalRanker):
            raise TypeError("不是 SceneConditionalRanker 模型文件")
        if getattr(obj, "scene_names", None) != tuple(SCENES):
            raise ValueError(f"{path}的场景定义与当前代码不一致，请运行train.py重新训练。")
        # 早期CLIP权重把未训练的场景项存成全零矩阵。两个视角都兼容旧文件，
        # 保留真正拟合过的场景项和手工特征模型。
        if getattr(obj, "ranking_input", None) in CLIP_RANKING_INPUTS:
            for head in (obj, getattr(obj, "full_frame_ranker", None)):
                if head is not None and head.w_scene is not None and not np.any(head.w_scene):
                    head.w_scene = None
        return obj


# ---------------- 模块级便捷接口（契约） ----------------
_DEFAULT_MODEL: Optional[SceneConditionalRanker] = None


def load_model(path: str | Path = LEGACY_MODEL_PATH) -> SceneConditionalRanker:
    global _DEFAULT_MODEL
    _DEFAULT_MODEL = SceneConditionalRanker.load(path)
    return _DEFAULT_MODEL


def predict_scores(features, scene_type, model: Optional[SceneConditionalRanker] = None) -> np.ndarray:
    """契约函数：给特征和场景，返回每张图的分数。"""
    global _DEFAULT_MODEL
    m = model or _DEFAULT_MODEL
    if m is None:
        m = load_model()
    return m.predict_scores(features, scene_type)


def rank_group(df: pd.DataFrame, scene_type, model: Optional[SceneConditionalRanker] = None) -> pd.DataFrame:
    """给一组图排序，返回带 score 的 DataFrame（降序）。"""
    out = df.copy()
    out["score"] = predict_scores(df, scene_type, model=model)
    return out.sort_values("score", ascending=False).reset_index(drop=True)
