"""接口自检：确认 C 能按契约调用 predict_scores。运行：python test_contract.py"""
import numpy as np
import pandas as pd

from ranker import load_model, predict_scores, rank_group

model = load_model("rank_model_mock.pkl")

df = pd.DataFrame({
    "group_id": ["g1"] * 4,
    "image_name": ["01.png", "02.png", "03.png", "04.png"],
    "sharpness": [2.4, 2.1, 2.9, 2.6],
    "exposure": [0.42, 0.51, 0.38, 0.47],
    "contrast": [0.21, 0.19, 0.26, 0.23],
    "saturation": [0.33, 0.36, 0.29, 0.31],
    "colorfulness": [0.27, 0.31, 0.22, 0.25],
    "saliency_ratio": [0.11, 0.13, 0.10, 0.12],
    "center_saliency": [0.52, 0.58, 0.49, 0.55],
    "edge_density": [0.11, 0.13, 0.14, 0.12],
    "skin_ratio": [0.04, 0.06, 0.03, 0.05],
    "megapixels": [2.0, 2.1, 1.9, 2.0],
    "clipping_ratio": [0.02, 0.03, 0.04, 0.02],
})

s1 = predict_scores(df, "风景", model=model)
s2 = predict_scores(df, {"风景": 0.8, "街拍": 0.2}, model=model)
s3 = predict_scores(df, [{"人像": 1.0}], model=model)

assert s1.shape == (4,), s1.shape
assert not np.allclose(s1, s2), "软标签没有起作用"
assert s1.std() > 0, "同一组内分数没有区分度"
print("pass")
print(rank_group(df, "风景", model=model)[["image_name", "score"]])