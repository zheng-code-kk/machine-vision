# 智能选片算法模型

从同一拍摄组中选出一张推荐照片，返回前三名、选片理由和可选的LLaVA画面细节。

仓库已包含训练数据和排序模型。默认使用仅在`testA`上训练的场景自适应双视角CLIP模型。详见[选片模型与验证结果](MODEL.md)。

## 目录结构

|目录|用途|
|---|---|
|[`core/`](core/)|选片流程、排序模型、场景分类和选片解释|
|[`features/`](features/)|图像特征、主体拖影和倾斜检测|
|[`preprocessing/`](preprocessing/)|候选图导出、数据划分、偏好对和场景标注|
|[`evaluation/`](evaluation/)|A集自检、留出组评测和场景权重对照|
|[`models/`](models/)|默认模型和三份对照模型的权重|
|[`tests/`](tests/)|回归测试和真实图片接口检查|
|[`experiments/`](experiments/README.md)|消融实验、LLaVA复选和旧版手工特征模型|
|[`requirements/`](requirements/)|LLaVA可选依赖|
|[`data/`](data/)、[`testA/`](testA/)、[`testC/`](testC/)|训练表、标注和原图|
|[`results/`](results/)|交叉验证明细和对照实验结果|

## 安装

以下命令均在仓库根目录运行。推荐使用Python 3.12。首次加载CLIP需要下载约600MB的编码器权重，或使用本机已有的Hugging Face缓存。

```bash
python -m pip install -r requirements.txt
```

## 快速开始

### 选片

启动界面后，输入单个拍摄组的原图目录，例如`testA/A08`。可用`--model`切换权重。

```bash
python app.py
```

|权重文件|用途|
|---|---|
|[`models/scene_adaptive.pkl`](models/scene_adaptive.pkl)|默认模型，按场景调整双视角和清晰度的权重|
|[`models/dual_view.pkl`](models/dual_view.pkl)|固定55/25/20权重的双视角对照|
|[`models/motion_tilt.pkl`](models/motion_tilt.pkl)|单视角CLIP与全图清晰度，含拖影和倾斜扣分|
|[`models/legacy.pkl`](models/legacy.pkl)|手工特征排序模型|

默认模型为`models/scene_adaptive.pkl`。它用A集20组、119张图和99条偏好对训练两个排序头。CLIP对每张图的中心视角计算五类场景概率，组内取平均，再按概率加权混合下表的预设比例。同组所有候选共用这套权重。界面显示本组实际比例。

|场景|中心裁剪CLIP|完整画幅CLIP|全图清晰度|
|---|---:|---:|---:|
|人像|60%|15%|25%|
|水面或建筑|45%|35%|20%|
|物体|55%|20%|25%|
|森林|50%|35%|15%|

主体定位可靠时才检测主体拖影，有可靠参照线时才判断明显倾斜。组内触发扣分时，融合分乘以0.95，再按两项合计强度扣除最多0.05分。

#### LLaVA选片解释

点击“开始选片”，默认模型会同时给出首选和选片理由。理由来自首选与第二名的实际分差，说明哪项优势最大，以及清晰度等因素如何影响结果。此时无需加载LLaVA。

点击“用LLaVA补充画面细节（可选）”后，本机模型只读取首选照片，尝试说明具体的画面特点及其效果。首次使用需要加载权重。同一进程最多缓存32条生成结果，照片的修改时间、大小、观察角度或模型配置改变后会重新生成。补充说明可能误读细节，不参与排序。

默认只读取本地LLaVA缓存，仓库不含大模型权重。可将[LLaVA-OneVision权重](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)放在`.cache/llava-onevision`，也可用以下命令安装解释依赖并允许首次下载约1.8GB的权重。

```bash
python -m pip install -r requirements/llava.txt
python app.py --llava
```

`python app.py --llava /path/to/llava-checkpoint`指定模型目录。`python app.py --no-llava`可隐藏补充说明按钮。缺少权重、生成失败或格式无效时保留评分依据。

代码入口`core.pipeline.run_pipeline`默认跳过LLaVA。返回值中的`explanation`是选片理由，`view_weights`是实际融合比例，`raw_scores`中的`contributions`是各项加权贡献。需要补充说明时，调用`core.pipeline.add_explanation(result)`复用本次排序，或在选片时传入`llava_model`指定模型。返回的`llava`字段记录生成状态和文本。

### 评测和旧模型对照

A集自检统一使用`evaluation/eval_testA.py`。默认输出汇总和逐组CSV。加`--summary-only`可只看汇总。自检会跳过LLaVA。A集已用于最终训练，报告成绩请用下一节的留一组交叉验证。

```bash
python -m evaluation.eval_testA
python -m evaluation.eval_testA --summary-only
python -m evaluation.eval_testA --method global --out fixed.csv
python app.py --model models/dual_view.pkl
```

`--method global`让自适应模型使用固定55/25/20权重，仍需CLIP编码图像。使用`--save-labels scenes.csv`保存场景分布后，可通过`--labels scenes.csv`复用。两种对照方式互斥。明细中的`center`、`full_frame`和`sharpness`记录实际融合权重。

单组目录和多组目录使用相同的图片规则。A集的GT照片参与排序，评测按文件名匹配真值，忽略扩展名大小写。也可用`--preferences`指定独立清单。无标注组只输出预测，不计入准确率。主体完整度仅在计算该信号的旧实验中输出。

### 复现场景自适应模型

在仓库根目录运行以下命令，使用新的导出目录。每轮留出一整组，用另外19组训练两个排序头。完成20轮后，用全部20组重新训练。以下命令将新权重和评测明细保存在`data-dual/`，方便与仓库提供的版本对照。

```bash
python -m preprocessing.prepare_candidates testA data-dual/prepared --testa-gt
python -m core.clip_ranker --data-dir data-dual --scene-adaptive --cross-validate --out-model data-dual/scene_adaptive.pkl --cv-results data-dual/leave_one_group_out_clip_scene_adaptive.csv
```

|留一组交叉验证|Top-1|Top-3|平均名次|
|---|---:|---:|---:|
|[固定55/25/20](results/leave_one_group_out_clip_dual_view.csv)|15/20|18/20|1.60|
|[CLIP场景自适应](results/leave_one_group_out_clip_scene_adaptive.csv)|16/20|18/20|1.55|

场景比例为人工预设，模型选择也参考了A集。Top-1多命中一组，仍需独立数据验证。可用`python -m evaluation.evaluate_scene_weights`复现对照，或查看[场景识别对照结果](results/leave_one_group_out_scene_weights.json)。

### 训练组覆盖率对照

每折只保留25%的偏好对时，先从每个训练组各抽一对，再随机补足，能否提高选片命中数？我们在同一批A集照片上用固定55/25/20双视角模型做了对照。两种方法在每一折使用相同数量的偏好对。

|抽样方法|每折偏好对|平均覆盖训练组|覆盖率|平均Top-1|平均Top-3|
|---|---:|---:|---:|---:|---:|
|合并后随机抽样|22～24|13.32/19|70.1%|11.67/20|17.67/20|
|每组先抽一对|22～24|19/19|100%|13.33/20|17.67/20|

三个种子下，Top-1分别多命中0组、3组和2组。每组先抽一对也会增加小组的抽样机会，结果仅反映这20组照片上的差异。

按上节导出一次候选图后，运行以下命令即可生成[五种设置的汇总表](results/ablation_model_coverage.csv)和[300条逐折记录](results/ablation_model_coverage_folds.csv)。抽样规则和论文附录命令见[实验说明](experiments/README.md#训练组覆盖率对照)。

```bash
python -m experiments.ablation_model coverage --data-dir data-dual
```

## 数据与测试

`testA/`保存119张原图，`data/`保存历史划分清单、特征表、偏好对和人工场景标注。历史15＋5流程按清单引用原图。`testC/`单独保留，未参与正式训练。

```bash
python -m unittest discover
python -m tests.test_contract
```

## 实验和历史版本

复现旧版手工特征模型时，运行`python -m preprocessing.prepare_legacy_data testA`可在新目录中生成训练和验证数据。参数与标注步骤见[独立数据目录](experiments/README.md#独立数据目录)。默认CLIP模型使用上文的`preprocessing/prepare_candidates.py`。

[实验说明](experiments/README.md)包括六种单视角消融实验、LLaVA复选、旧版手工模型和可选的OpenCV与绘图工具。正式训练默认使用场景自适应版，可通过`--dual-view`或`--motion-tilt`切换对照模型。
