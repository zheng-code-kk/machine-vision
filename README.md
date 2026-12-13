# 智能选片算法模型（分工A）

同一场景的一组照片里，自动判断场景类型，并给每张图打一个“值得保留”的分数。
本项目只负责 **A：算法模型**，数据（B）与集成（C）在各自部分完成。

> 仓库已包含训练数据和排序模型。默认使用仅在`testA`上训练的场景自适应双视角CLIP模型，交接说明见[A部分说明](A部分说明.md)。

## 目录

| 文件 | 作用 |
| --- | --- |
| `features.py` | 图像 → 数值特征，列名即接口契约 |
| `scene_classifier.py` | CLIP 零样本场景识别 + 组级投票，输出软标签 |
| `ranker.py` | 场景条件化排序模型，对外提供 `predict_scores` |
| `train.py` | 一键训练，产出 `rank_model.pkl` 与训练日志 |
| `clip_ranker.py` | 期末候选排序模型，支持按拍摄组交叉验证和全量重训 |
| `extract_weights.py` | 分场景特征权重图 `feature_weights.png` |
| `eval_testA.py` | 在测试集 A（20 组带 GT）上自检 Top-1 / Top-3 |
| `test_contract.py` | 用真实训练照片和正式模型检查排序接口 |
| `evaluate_val.py` | 按划分清单评测5个留出的真实验证组 |

## 安装

```bash
python -m pip install -r requirements.txt -r requirements-clip.txt
```

CLIP 权重默认从 hf-mirror 下载（`scene_classifier.py` 里已设置 `HF_ENDPOINT`），首次运行约 600 MB。
双视角模型需要CLIP编码器。历史手工特征模型可以用`--method global`跳过场景识别。

## 快速开始

### B集选片

在仓库根目录运行以下命令。输入单个拍摄组的原图目录，记录首选的原始文件名。

```bash
python app.py
```

默认模型为`rank_model_clip_scene_adaptive_all_groups.pkl`。它用A集20组、119张图和99条偏好对训练两个排序头。CLIP对每张图的中心视角计算五类场景概率，组内取平均，再按概率加权混合下表的预设比例。同组所有候选共用这套权重。界面显示本组实际比例。

|场景|中心裁剪CLIP|完整画幅CLIP|全图清晰度|
|---|---:|---:|---:|
|人像|60%|15%|25%|
|水面或建筑|45%|35%|20%|
|物体|55%|20%|25%|
|森林|50%|35%|15%|

主体定位可靠时才检测主体拖影，有可靠参照线时才判断明显倾斜。组内触发扣分时，融合分乘以0.95，再按两项合计强度扣除最多0.05分。

#### LLaVA选片解释

界面先展示首选和评分依据。评分依据来自首选与第二名之间贡献最大的加权分差。随后本机LLaVA读取首选照片，根据评分依据提示的观察方向补充中文解读。它看不到候选列表，也无法改变分数、首选或前三名。生成内容可能误读细节，请结合原图核对。

默认只读取本地LLaVA缓存。可将[LLaVA-OneVision权重](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)放在`.cache/llava-onevision`，也可用以下命令安装解释依赖并允许首次下载约1.8GB的权重。

```bash
python -m pip install "transformers>=4.57" torchvision
python app.py --llava
```

`python app.py --llava /path/to/llava-checkpoint`指定模型目录。`python app.py --no-llava`或取消勾选解释选项可跳过生成。缺少权重、生成失败或格式无效时保留评分依据。

代码入口为`pipeline.run_pipeline`。返回值中的`view_weights`是实际融合比例，`raw_scores`中的`contributions`是各项加权贡献，`llava`记录解释状态和生成文本。批量评测传入`llava_model=None`可跳过解释。

### 评测和旧模型对照

`python evaluate_testA.py`汇总20组，`python eval_testA.py`保存逐组结果，`python evaluate_val.py`评测原划分中的5组。三个入口默认使用场景自适应模型，均跳过LLaVA。A集已参与最终训练，这些结果仅供自检。以下命令可切换至固定55/25/20版。

```bash
python app.py --model rank_model_clip_dual_view_all_groups.pkl
```

### 复现场景自适应模型

在仓库根目录运行以下命令，使用新的导出目录。每轮留出一整组，用另外19组训练两个排序头。完成20轮后，用全部20组重新训练并保存模型。

```bash
python prepare_candidates.py testA data-dual/prepared --testa-gt
python clip_ranker.py --data-dir data-dual --scene-adaptive --cross-validate --out-model rank_model_clip_scene_adaptive_all_groups.pkl --cv-results results/leave_one_group_out_clip_scene_adaptive.csv
```

|A集留一组交叉验证|Top-1|Top-3|平均名次|
|---|---:|---:|---:|
|[固定55/25/20](results/leave_one_group_out_clip_dual_view.csv)|15/20|18/20|1.60|
|[CLIP场景自适应](results/leave_one_group_out_clip_scene_adaptive.csv)|16/20|18/20|1.55|

场景比例为人工预设，模型选择也参考了A集。Top-1多命中一组，仍需独立数据验证。可用`python evaluate_scene_weights.py`复现对照，或查看[场景识别对照结果](results/leave_one_group_out_scene_weights.json)。历史复选实验独立保留在`llava_reranker.py`，应用不再调用它。

### 历史15＋5对照

默认路径以仓库根目录为准。B将数据写入`data/`，A读取同目录的三份训练表并生成`rank_model.pkl`，C读取该模型和`data/val_groups/`进行评测。

```bash
# 校验仓库自带的真实训练组场景标注
python prepare_scene_labels.py data/train_groups data/train_scene_labels.csv --validate

# A：训练并导出权重图
python train.py
python extract_weights.py

# C：检查排序接口并评测5组验证图片
python test_contract.py
python evaluate_val.py --model rank_model.pkl
```

### 按候选原图的选片清单训练和验证

仓库自带的训练表和模型来自旧版`GT.jpg`数据。迁移时使用下列命令生成一套新的训练表和模型。

原图清单包含`group_id,preferred_image`两列，每组一行。例如`A01,07.png`表示选中这组的`07.png`。文件名须对应候选原图。统一导出会跳过旧版`GT.*`副本，并把选中图记录为导出后的文件名。

若沿用同一批20组及相同的划分种子，可复用已有场景标签：

```bash
python run_b.py /path/to/original-groups data-preferences --preferences /path/to/preferences.csv
python train.py --features data-preferences/train_features.csv \
                --pairs data-preferences/train_pairs.csv \
                --labels data/train_scene_labels.csv \
                --out-model data-preferences/rank_model.pkl --log data-preferences/train_log.txt
python evaluate_val.py --data-dir data-preferences --model data-preferences/rank_model.pkl
```

验证时自动读取数据目录下的`prepared/preferences.csv`，也可用`--preferences`指定清单。要评测刚训练的手工特征模型，请显式传入`--model`。

随`testA`发布的说明将`GT.jpg`标为最终选中的照片，编号PNG为同组的其他候选。只有这套数据时，可使用`--testa-gt`导入。整组采用统一JPEG编码和约3.69万像素的预算，保持宽高比，选中项写入独立清单。此前已经形成的导出痕迹可能仍留在像素里。

```bash
python run_b.py /path/to/testA data-preferences --testa-gt
```

### CLIP和主体清晰度候选模型

先统一导出`testA`，再复用现有CLIP权重训练成对排序。候选模型把47.5%分给CLIP、37.5%分给全图清晰度、10%分给主体清晰度，主体完整度的扣分上限为5%。组内至少两张图定位到可比较的主体时才启用主体清晰度。对主体定位不可靠的照片，这10%归回全图清晰度。

`--cross-validate`使用`prepared/groups`中的全部拍摄组。每轮留出一个完整拍摄组，从其余组构建偏好对并训练。每组得到一次独立于该轮训练的预测，结果写入交叉验证明细CSV。汇总结束后用全部组重训供B使用的模型。

```bash
python prepare_candidates.py /path/to/testA data-preferences/prepared --testa-gt
python clip_ranker.py --data-dir data-preferences --cross-validate
python app.py --model data-preferences/rank_model_clip_subject_all_groups.pkl
```

已经有`prepared`目录时可从第二条命令开始。报告A的结果时使用交叉验证明细。网页输入已经统一导出的目录时，用`--prepared`启动，直接读取导出图像。原始候选图在内存中统一到训练使用的规格，推荐结果指向原始文件。

也可以用`--full-sharpness`评测和训练CLIP＋全图清晰度对照版。两项都按组标准化，各占50%。

```bash
python clip_ranker.py --data-dir data-preferences --cross-validate --full-sharpness
python app.py --model data-preferences/rank_model_clip_full_all_groups.pkl
```

可用`--composition`做构图对照实验。CLIP和全图清晰度各占47.5%，主体外接框占比和最窄边距各占2.5%。两项分别在主体占比达到25%、最窄边距达到5%时获得满分。同组至少两张主体定位可靠时才启用构图项，整组定位不足时回退到50/50。

```bash
python clip_ranker.py --data-dir data-preferences --cross-validate --composition
```

`--edge-clutter`可单独评测边缘干扰。CLIP和全图清晰度各占47.5%，画框边缘局部突兀的色差最多扣5%。检测到的主体占据边缘色块时，该色块从扣分计算中排除。

```bash
python clip_ranker.py --data-dir data-preferences --cross-validate --edge-clutter
```

`--motion-blur`可单独评测主体运动拖影。检测要求前景定位可靠，主体内部至少三个方向有足够边缘。方向性拖影最多扣5%，触发时CLIP和全图清晰度各占47.5%。

```bash
python clip_ranker.py --data-dir data-preferences --cross-validate --motion-blur
```

`--tilt`可单独评测画面倾斜。先查找画面中足够长的近水平或近垂直参照线。倾斜绝对值超过3°才开始扣分，最多扣5%。缺少一致参照线时沿用基础评分。

```bash
python clip_ranker.py --data-dir data-preferences --cross-validate --tilt
```

`--motion-tilt`把这两项扣分合到同一份模型。主体定位可靠且主体内至少三个方向有足够边缘时，才判断拖影。画面有一致的长参照线且估计角度超过3°时，才对倾斜扣分。两项各自触发，合计最多扣5%，均未触发时按50/50基础分排序。

此模式重训时会记录训练集中双候选组的CLIP和全图清晰度的组内标准差中位数。只在恰好两张候选时，以该中位数为对应标准差的下限。留一组验证每折只用训练组计算下限。

```bash
python clip_ranker.py --data-dir data-preferences --cross-validate --motion-tilt
python app.py --model data-preferences/rank_model_clip_motion_tilt_all_groups.pkl
```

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

## 历史场景条件排序模型

得分函数：

\[
s(x)=\mathbf{w}_{\text{global}}^{\top}\mathbf{x}+\sum_{s} p_s\,\mathbf{w}_s^{\top}\mathbf{x}
\]

\(p_s\) 是场景概率向量，\(\mathbf{w}_s\) 是场景专属权重偏置。同一张图在不同场景下得分不同，这就是“分场景偏好”的实现方式。训练用 Bradley-Terry 成对损失 + L2 正则，Adam 优化，特征做标准化。

训练集有15组真实照片、88张图和73个组内偏好对，采用带L2正则的线性模型控制过拟合。

## 评测口径

- 每轮留出`testA`的一个完整拍摄组，用其余19组分别拟合两个视角的特征标准化参数和排序权重。仅对双候选组使用训练折估计的分数标准差下限。
- 交叉验证后用全部20组重训，供B集推理。`testC`不参与本次训练或验证。
- 历史手工特征模型的15＋5划分由`data/split_manifest.csv`记录。

## 已知限制

- 场景概率取决于当前CLIP提示词。可用`--method global`对照全局排序结果，检验场景信息对选片的影响。
- `openai/clip-vit-base-patch32` 在 CPU 上对 140 张图做推理约 1 分钟，可接受；换 ViT-L/14 精度更高但模型 1.7 GB，答辩机器不一定吃得下。
- A、C两集的候选图数量分布不同，报告按数据集列出命中组数和总组数。

## 交付物

- [x] `scene_classifier.py`
- [x] `train.py`
- [x] `rank_model.pkl`（由仓库中的三份真实训练CSV生成）
- [ ] `feature_weights.png`（可运行`python extract_weights.py`导出当前模型的权重图）
- [x] `train_log.txt`（训练细节，供报告“可重复实验”用）
