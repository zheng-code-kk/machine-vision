# 历史实验与复现

所有命令从仓库根目录执行。复现CLIP实验前，先按[主说明](../README.md#复现场景自适应模型)生成`data-dual/prepared`。正式模型和实验共用相同的候选预处理、留组划分和偏好训练函数。

## 训练组覆盖率对照

对应论文第5.7、5.8节。若已生成`data-dual/prepared`，跳过第一条命令。第二条命令会重新拟合排序头，覆盖下列两份CSV，保留正式模型权重。

```bash
python -m preprocessing.prepare_candidates testA data-dual/prepared --testa-gt
python -m experiments.ablation_model coverage --data-dir data-dual
```

每轮从A集20组中留出一组。其余19组的图像都参与特征标准化，只有被抽中的偏好对参与排序损失。两个排序头共用同一批偏好对，中心裁剪、完整画幅和清晰度的权重固定为55%、25%、20%。

- `pool`将训练组的偏好对合并后无放回抽样，分别保留100%、75%、50%、25%。
- `cover`在25%下先从每组随机选一对，再从剩余对中无放回补足。若总数不足以覆盖所有组，程序会报错。

每折按`max(1, round(该折可用对数×保留比例))`确定抽样数量。全数据共有99对，扣除留出组后每折剩89～98对，取25%得到22～24对。旧命令`python -m experiments.ablation_model pairs`仍生成[训练规模表](../results/ablation_model_pairs.csv)，其中`pairs`按全部99对估算。查看实际训练量请用逐折表的`training_pairs`。

### 结果与读法

[汇总表](../results/ablation_model_coverage.csv)按抽样方法和比例统计。三个数字依次对应种子0、1、2的Top-1命中组数。每个设置和种子初始化一次随机数生成器，在20折间连续抽样。

|方法|保留比例|每折偏好对|平均覆盖组数|覆盖率|各次Top-1|平均Top-1|平均Top-3|平均名次|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|pool|100%|89～98|19.00|100%|15/15/15|15.00|18.00|1.600|
|pool|75%|67～74|18.42|96.9%|15/14/15|14.67|18.00|1.633|
|pool|50%|44～49|16.88|88.9%|15/14/14|14.33|18.00|1.767|
|pool|25%|22～24|13.32|70.1%|14/9/12|11.67|17.67|1.933|
|cover|25%|22～24|19.00|100%|14/12/14|13.33|17.67|1.800|

[逐折表](../results/ablation_model_coverage_folds.csv)共5种设置×3个种子×20个留出组。至少贡献一对的训练组计入`groups_with_pairs`，除以19得到该折覆盖率。`truth_rank`记录人工选中图的名次，`top1_hit`和`top3_hit`分别记录是否排第一和是否进入前三。

在25%下按`seed`和`held_out`配对比较，两种方法累计命中35次和40次，平均每次相差5/3≈1.67组。种子0下两者都命中14组，但改用逐组抽样后，A04由错变对，A19由对变错。三次运行重复使用同一批照片，不能当成60个独立样本。逐组抽样还改变了大小组之间的抽样比例。

论文附录A的命令使用同一套实现，单独将逐折表写入指定路径。

```bash
python check_sampling.py --data-dir data-dual --out check_sampling.csv
```

## 单视角实验

```bash
python -m experiments --data-dir data-dual --cross-validate --subject
```

将最后一个参数替换为下表中的任意一项。结果和模型默认保存在指定的数据目录中。用`python app.py --model 模型路径`加载旧模型。已统一导出的照片可加`--prepared`跳过重复处理。

|参数|对照内容|
|---|---|
|`--subject`|CLIP与全图、主体清晰度及完整度|
|`--full-sharpness`|CLIP与全图清晰度各占50%|
|`--composition`|主体占比与边距|
|`--edge-clutter`|画面边缘干扰|
|`--motion-blur`|只检查可靠主体内的方向性拖影|
|`--tilt`|只检查有可靠参照线的倾斜|

历史复选代码在`experiments/llava_reranker.py`。它只用于复现实验。正式应用通过`core/llava_explainer.py`解释已选照片。

## 手工特征与历史15＋5划分

仓库内的`data/split_manifest.csv`记录训练组和验证组，直接引用`testA/`原图。独立生成的数据目录仍使用各自的`train_groups/`与`val_groups/`。原先的通用特征提取入口已合并到`features/image_features.py`。

```bash
python -m preprocessing.prepare_scene_labels testA data/train_scene_labels.csv --validate
python -m experiments.legacy.train
python -m tests.test_contract
python -m evaluation.evaluate_val --model models/legacy.pkl
```

`experiments/legacy/train.py`读取`data/train_features.csv`、`data/train_pairs.csv`和`data/train_scene_labels.csv`，默认会覆盖仓库的`models/legacy.pkl`与`experiments/legacy/train_log.txt`。手工特征接口仍支持`core.ranker.load_model`、`core.ranker.predict_scores`和`core.ranker.rank_group`。旧版15组留一组验证Top-1为8/15，独立的5组留出验证Top-1为2/5。

## 可选分析工具

仅以下工具需要额外安装Matplotlib和OpenCV。权重图、旧训练日志和过往修复说明保存在`experiments/legacy/`。旧修复说明记录的是当时的接口，当前命令以本页为准。

```bash
python -m pip install -r experiments/legacy/requirements.txt
python -m experiments.legacy.extract_weights
python -m experiments.legacy.opencv_features testA opencv.csv
```

## 独立数据目录

[手工特征数据准备脚本](../preprocessing/prepare_legacy_data.py)按15组训练、5组验证划分照片，生成特征表、偏好对和场景标注模板。默认输出到`data-local/`，自定义输出目录也须使用新路径。

```bash
python -m preprocessing.prepare_legacy_data testA
```

填写`data-local/train_scene_labels.csv`后，训练时用`--features`、`--pairs`和`--labels`指定新目录中的文件。`experiments/legacy/train.py`默认读取仓库的`data/`目录。

### 按候选原图的选片清单训练和验证

仓库自带的训练表和模型来自旧版`GT.jpg`数据。迁移时使用下列命令生成一套新的训练表和模型。

原图清单包含`group_id,preferred_image`两列，每组一行。例如`A01,07.png`表示选中这组的`07.png`。文件名须对应候选原图。统一导出会跳过旧版`GT.*`副本，并把选中图记录为导出后的文件名。

若沿用同一批20组及相同的划分种子，可复用已有场景标签：

```bash
python -m preprocessing.prepare_legacy_data /path/to/original-groups data-preferences --preferences /path/to/preferences.csv
python -m experiments.legacy.train --features data-preferences/train_features.csv \
                --pairs data-preferences/train_pairs.csv \
                --labels data/train_scene_labels.csv \
                --out-model data-preferences/rank_model.pkl --log data-preferences/train_log.txt
python -m evaluation.evaluate_val --data-dir data-preferences --model data-preferences/rank_model.pkl
```

验证时自动读取数据目录下的`prepared/preferences.csv`，也可用`--preferences`指定清单。要评测刚训练的手工特征模型，请显式传入`--model`。

随`testA`发布的说明将`GT.jpg`标为最终选中的照片，编号PNG为同组的其他候选。只有这套数据时，可使用`--testa-gt`导入。整组采用统一JPEG编码和约3.69万像素的预算，保持宽高比，选中项写入独立清单。此前已经形成的导出痕迹可能仍留在像素里。

```bash
python -m preprocessing.prepare_legacy_data /path/to/testA data-preferences --testa-gt
```
