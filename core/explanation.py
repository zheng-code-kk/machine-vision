"""根据手工特征比较排名前两位的照片。"""

from pathlib import Path

import pandas as pd


def generate_explanation(scene: str, results: list, best_image_path: str,
                         feats_df: pd.DataFrame | None = None) -> str:
    name = Path(best_image_path).name
    reason = f"推荐保留{name}。"
    if scene and scene != "未知":
        reason += f"本组识别为{scene}场景。"
    if len(results) < 2 or feats_df is None or "image_name" not in feats_df:
        return reason

    runner_up = results[1]
    other = runner_up.get("image_name") or Path(runner_up.get("image_path", "")).name
    features = feats_df.set_index("image_name")
    if not features.index.is_unique or name not in features.index or other not in features.index:
        return reason

    first = pd.to_numeric(features.loc[name], errors="coerce")
    second = pd.to_numeric(features.loc[other], errors="coerce")
    details = []
    if "sharpness" in features and first["sharpness"] > second["sharpness"] * 1.05:
        details.append("全图清晰度更高")
    for column, threshold, text in (
        ("exposure", 0.05, "平均亮度更高"),
        ("center_saliency", 0.05, "显著区域更集中在画面中央"),
        ("colorfulness", 0.02, "色彩更丰富"),
    ):
        if column in features and first[column] > second[column] + threshold:
            details.append(text)

    if details:
        return reason + f"与{other}相比，这张照片{'、'.join(details[:2])}。"
    return reason
