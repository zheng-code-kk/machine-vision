"""数据集和模型路径均以仓库根目录为基准。"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
CACHE_DIR = ROOT_DIR / ".cache"
DATA_DIR = ROOT_DIR / "data"
TESTA_DIR = ROOT_DIR / "testA"
MODEL_PATH = MODELS_DIR / "scene_adaptive.pkl"
# 手工特征训练、权重图和表格打分接口仍使用独立的旧模型。
LEGACY_MODEL_PATH = MODELS_DIR / "legacy.pkl"
