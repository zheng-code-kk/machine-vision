# 智能选片 · 算法模型（分工 A）

同一场景的一组照片里，自动判断场景类型，并给每张图打一个“值得保留”的分数。
本项目只负责 **A：算法模型**，数据（B）与集成（C）在各自部分完成。

> 仓库已包含真实训练数据和排序模型。训练与验证按`data/split_manifest.csv`分组，交接说明见[A部分说明](A部分说明.md)。

## 目录

| 文件 | 作用 |
| --- | --- |
| `features.py` | 图像 → 数值特征，列名即接口契约 |
| `scene_classifier.py` | CLIP 零样本场景识别 + 组级投票，输出软标签 |
| `ranker.py` | 场景条件化排序模型，对外提供 `predict_scores` |
| `train.py` | 一键训练，产出 `rank_model.pkl` 与训练日志 |
| `extract_weights.py` | 分场景特征权重图 `feature_weights.png` |
| `eval_testA.py` | 在测试集 A（20 组带 GT）上自检 Top-1 / Top-3 |
| `test_contract.py` | 用真实训练照片和正式模型检查排序接口 |
| `evaluate_val.py` | 按划分清单评测5个留出的真实验证组 |

## 安装

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

CLIP 权重默认从 hf-mirror 下载（`scene_classifier.py` 里已设置 `HF_ENDPOINT`），首次运行约 600 MB。
CLIP不可用时只使用全局排序权重，`method`记录为`global`。可以用`--method global`显式跳过场景识别。

## 快速开始

默认路径以仓库根目录为准。B将数据写入`data/`，A读取同目录的三份训练表并生成`rank_model.pkl`，C读取该模型和`data/val_groups/`进行评测。

```bash
# 校验仓库自带的真实训练组场景标注
python prepare_scene_labels.py data/train_groups data/train_scene_labels.csv --validate

# A：训练并导出权重图
python train.py
python extract_weights.py

# C：检查排序接口并评测5组验证图片
python test_contract.py
python evaluate_val.py
```

需要从另一批原图生成训练表时，用`python run_b.py /path/to/testA /path/to/new-data`划分，再填写该批训练组的场景标注。

## 接口契约

### B → A：三份 CSV

`train_features.csv`

| group_id | image_name | sharpness | exposure | contrast | saturation | colorfulness | saliency_ratio | center_saliency | edge_density | skin_ratio | megapixels | clipping_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A01 | 03.png | 3.2196 | 0.4269 | 0.2206 | … | | | | | | | |

列名以 `features.py` 的 `FEATURE_COLUMNS` 为准；若 B 少算某几列，`train.py` 会自动只用交集列，不会报错。
`megapixels`保留在特征表中用于数据检查，排序训练和新模型打分时会忽略该列。

`train_pairs.csv`：`group_id, winner, loser, label`，winner 是 GT，label 恒为 1。

`train_scene_labels.csv`：`group_id,scene,secondary_scene`。主场景和可选次场景均可选人像、水面、建筑、物体或森林。有次场景时主次权重分别为0.7和0.3，留空或使用单场景表时主场景权重为1.0。

### A → C：一个函数

```python
from ranker import load_model, predict_scores

model = load_model()
scores = predict_scores(features_df, scene_type, model=model)
# features_df: 一行一张图，列名与训练一致，id 列自动忽略
# scene_type : "森林"、{"森林": 0.8, "水面": 0.2}，或 None（只用全局权重）
# 返回       : np.ndarray，分数越高越值得选
```

C 的流水线里顺序是：`scene_classifier` 出场景 → B 的特征 → `predict_scores` 打分。
**测试时必须让模型自己猜场景，不能读 `train_scene_labels.csv`**，否则失去意义。

权重文件记录场景及其顺序，旧权重需要运行`python train.py`重新生成。用`--labels`复用旧版程序生成的场景CSV时，也需用新版场景定义重算。

## 模型说明

得分函数：

\[
s(x)=\mathbf{w}_{\text{global}}^{\top}\mathbf{x}+\sum_{s} p_s\,\mathbf{w}_s^{\top}\mathbf{x}
\]

\(p_s\) 是场景概率向量，\(\mathbf{w}_s\) 是场景专属权重偏置。同一张图在不同场景下得分不同，这就是“分场景偏好”的实现方式。训练用 Bradley-Terry 成对损失 + L2 正则，Adam 优化，特征做标准化。

训练集有15组真实照片、88张图和73个组内偏好对，采用带L2正则的线性模型控制过拟合。

## 红线

- 训练使用`data/split_manifest.csv`中标为`train`的15组，另5组留作验证。
- 场景识别是零样本推理，不参与训练，不看任何人工标签。
- 测试集 A 只用于自检，不能反向调参。

## 已知限制

- 场景概率取决于当前CLIP提示词。可用`--method global`对照全局排序结果，检验场景信息对选片的影响。
- `openai/clip-vit-base-patch32` 在 CPU 上对 140 张图做推理约 1 分钟，可接受；换 ViT-L/14 精度更高但模型 1.7 GB，答辩机器不一定吃得下。
- 训练集只有15组、73个偏好对，报告里建议同时列出评测组数和命中组数。

## 交付物

- [x] `scene_classifier.py`
- [x] `train.py`
- [x] `rank_model.pkl`（由仓库中的三份真实训练CSV生成）
- [ ] `feature_weights.png`（可运行`python extract_weights.py`导出当前模型的权重图）
- [x] `train_log.txt`（训练细节，供报告“可重复实验”用）
