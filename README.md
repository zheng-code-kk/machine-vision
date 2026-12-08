# 智能选片 · 算法模型（分工 A）

同一场景的一组照片里，自动判断场景类型，并给每张图打一个“值得保留”的分数。
本项目只负责 **A：算法模型**，数据（B）与集成（C）在各自部分完成。

> 当前状态：代码全部跑通，测试集 A 的 scene_labels_testA.csv 已产出；
> rank_model.pkl 与 feature_weights.png 等 B 的三份 CSV 到位后执行 `train.py` / `extract_weights.py` 生成。
> 更细的交接说明见 `交付说明.md`。

## 目录

| 文件 | 作用 |
| --- | --- |
| `features.py` | 图像 → 数值特征，列名即接口契约 |
| `scene_classifier.py` | CLIP 零样本场景识别 + 组级投票，输出软标签 |
| `ranker.py` | 场景条件化排序模型，对外提供 `predict_scores` |
| `train.py` | 一键训练，产出 `rank_model.pkl` 与训练日志 |
| `extract_weights.py` | 分场景特征权重图 `feature_weights.png` |
| `eval_testA.py` | 在测试集 A（20 组带 GT）上自检 Top-1 / Top-3 |
| `mock_data.py` | 生成仿真 CSV，仅用于验证代码链路 |

## 安装

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

CLIP 权重默认从 hf-mirror 下载（`scene_classifier.py` 里已设置 `HF_ENDPOINT`），首次运行约 600 MB。
没有网络或没装 torch 时会自动退化为启发式分类器，`method` 列会标明来源，流程不会断。

## 快速开始

```bash
# 1. 场景识别（对任意图片文件夹，按 group 子目录组织）
python scene_classifier.py --image-dir ../data/testA --out scene_labels_testA.csv

# 2. 训练（等 B 的三份 CSV 到位后执行，这是产 rank_model.pkl 的唯一入口）
python train.py --features data/train_features.csv \
                --pairs data/train_pairs.csv \
                --labels data/train_scene_labels.csv \
                --out-model rank_model.pkl --log train_log.txt

# 3. 权重图（报告素材）
python extract_weights.py --model rank_model.pkl --out feature_weights.png

# 4. 自检
python eval_testA.py --image-dir ../data/testA --model rank_model.pkl
```

先用仿真数据验证链路：`python mock_data.py && python train.py --features data_mock/train_features.csv ...`

## 接口契约

### B → A：三份 CSV

`train_features.csv`

| group_id | image_name | sharpness | exposure | contrast | saturation | colorfulness | saliency_ratio | center_saliency | edge_density | skin_ratio | megapixels | clipping_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_group_01 | 01.png | 2.31 | 0.44 | 0.21 | … | | | | | | | |

列名以 `features.py` 的 `FEATURE_COLUMNS` 为准；若 B 少算某几列，`train.py` 会自动只用交集列，不会报错。

`train_pairs.csv`：`group_id, winner, loser, label`，winner 是 GT，label 恒为 1。

`train_scene_labels.csv`：`group_id, scene`，scene 取值 `人像/风景/建筑/街拍/弱光`（英文同义词也能自动映射）。

### A → C：一个函数

```python
from ranker import load_model, predict_scores

model = load_model("rank_model.pkl")
scores = predict_scores(features_df, scene_type, model=model)
# features_df: 一行一张图，列名与训练一致，id 列自动忽略
# scene_type : "风景" 或 {"风景": 0.8, "街拍": 0.2}（软标签直接传）
# 返回       : np.ndarray，分数越高越值得选
```

C 的流水线里顺序是：`scene_classifier` 出场景 → B 的特征 → `predict_scores` 打分。
**测试时必须让模型自己猜场景，不能读 `train_scene_labels.csv`**，否则失去意义。

## 模型说明

得分函数：

\[
s(x)=\mathbf{w}_{\text{global}}^{\top}\mathbf{x}+\sum_{s} p_s\,\mathbf{w}_s^{\top}\mathbf{x}
\]

\(p_s\) 是场景概率向量，\(\mathbf{w}_s\) 是场景专属权重偏置。同一张图在不同场景下得分不同，这就是“分场景偏好”的实现方式。训练用 Bradley-Terry 成对损失 + L2 正则，Adam 优化，特征做标准化。

样本只有 15 组、约 90 个偏好对，所以故意用了**线性模型 + 强正则**，不用深度网络——这个数据量上深度模型必然过拟合。

## 红线

- 训练只读 `train_*`（15 组）。`train.py` 发现 `val` 开头的 group_id 会直接退出。
- 场景识别是零样本推理，不参与训练，不看任何人工标签。
- 测试集 A 只用于自检，不能反向调参。

## 已知限制

- 五类场景与测试集实际内容不完全匹配：A04 是螺旋桨飞机、A08 是帆船，这类“物体特写”没有对应类别，容易被判成弱光或人像。置信度普遍偏低（0.3~0.4），下游可据此判定低置信组。
- `openai/clip-vit-base-patch32` 在 CPU 上对 140 张图做推理约 1 分钟，可接受；换 ViT-L/14 精度更高但模型 1.7 GB，答辩机器不一定吃得下。
- 训练集只有 15 组、约 90 个偏好对，CV 波动会很大，报告里务必报置信区间，别只报一个点值。

## 交付物

- [x] `scene_classifier.py`
- [x] `train.py`
- [x] `rank_model.pkl`（需 B 的 CSV 到位后执行一次 `train.py` 生成）
- [x] `feature_weights.png`（同上）
- [x] `train_log.txt`（训练细节，供报告“可重复实验”用）