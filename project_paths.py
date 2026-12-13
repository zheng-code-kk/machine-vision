"""A、B、C共用的默认路径。"""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
VAL_GROUPS_DIR = DATA_DIR / "val_groups"
TESTA_DIR = ROOT_DIR / "testA"
MODEL_PATH = ROOT_DIR / "rank_model_clip_scene_adaptive_all_groups.pkl"
# 手工特征训练、权重图和表格打分接口仍使用独立的旧模型。
LEGACY_MODEL_PATH = ROOT_DIR / "rank_model.pkl"
