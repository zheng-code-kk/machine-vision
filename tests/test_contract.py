"""用真实训练照片检查排序接口。运行：python -m tests.test_contract"""
import numpy as np
import pandas as pd

from core.project_paths import DATA_DIR, TESTA_DIR
from core.ranker import SCENES, load_model, predict_scores, rank_group
from experiments.legacy.train import build_scene_map
from features.image_features import extract_folder


def main():
    labels = pd.read_csv(DATA_DIR / "train_scene_labels.csv", encoding="utf-8-sig")
    scenes = build_scene_map(labels, "scene")
    group_id, weights = next((group, scene) for group, scene in scenes.items()
                             if isinstance(scene, dict))
    df = extract_folder(str(TESTA_DIR / group_id))
    model = load_model()

    primary, secondary = weights
    hard = predict_scores(df, primary, model=model)
    soft = predict_scores(df, weights, model=model)
    wrapped = predict_scores(df, [weights], model=model)
    secondary_scores = predict_scores(df, secondary, model=model)
    global_scores = predict_scores(df, None, model=model)

    for scores in (hard, soft, wrapped):
        assert scores.shape == (len(df),) and np.isfinite(scores).all()
    assert "megapixels" not in model.feature_names
    assert model.scene_names == tuple(SCENES)
    standardized = (df[model.feature_names].to_numpy() - model.mean) / model.std
    np.testing.assert_allclose(global_scores, standardized @ model.w_global)
    np.testing.assert_array_equal(soft, predict_scores(df.drop(columns="megapixels"), weights, model=model))
    np.testing.assert_allclose(soft, weights[primary] * hard + weights[secondary] * secondary_scores)
    np.testing.assert_allclose(wrapped, soft)
    assert not np.allclose(hard, soft), "软标签没有起作用"
    assert hard.std() > 0, "同一组内分数没有区分度"
    ranked = rank_group(df, weights, model=model)
    assert ranked["score"].is_monotonic_decreasing
    assert set(ranked["image_name"]) == set(df["image_name"])
    print(f"pass: {group_id} ({len(df)} 张真实图片)")
    print(ranked[["image_name", "score"]])


if __name__ == "__main__":
    main()
