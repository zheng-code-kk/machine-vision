"""A、B、C共用的默认路径。"""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
VAL_GROUPS_DIR = DATA_DIR / "val_groups"
MODEL_PATH = ROOT_DIR / "rank_model.pkl"
