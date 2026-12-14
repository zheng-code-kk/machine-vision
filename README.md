# 智能选片算法模型

从同一拍摄组中选出一张推荐照片，返回前三名、实际评分依据和可选的LLaVA画面解读。

仓库已包含训练数据和排序模型。默认使用仅在`testA`上训练的场景自适应双视角CLIP模型。详见[选片模型与验证结果](MODEL.md)。

## 安装

在仓库根目录运行以下命令。推荐使用Python 3.12。首次加载CLIP需要下载约600MB的编码器权重，或使用本机已有的Hugging Face缓存。

```bash
python -m pip install -r requirements.txt
```

## 快速开始

### 选片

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

默认只读取本地LLaVA缓存，仓库不含大模型权重。可将[LLaVA-OneVision权重](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)放在`.cache/llava-onevision`，也可用以下命令安装解释依赖并允许首次下载约1.8GB的权重。

```bash
python -m pip install -r requirements-llava.txt
python app.py --llava
```

`python app.py --llava /path/to/llava-checkpoint`指定模型目录。`python app.py --no-llava`或取消勾选解释选项可跳过生成。缺少权重、生成失败或格式无效时保留评分依据。

代码入口为`pipeline.run_pipeline`。返回值中的`view_weights`是实际融合比例，`raw_scores`中的`contributions`是各项加权贡献，`llava`记录解释状态和生成文本。批量评测传入`llava_model=None`可跳过解释。

### 评测和旧模型对照

A集自检统一使用`eval_testA.py`。默认输出汇总和逐组CSV。加`--summary-only`可只看汇总。自检会跳过LLaVA。A集已用于最终训练，报告成绩请用下一节的留一组交叉验证。

```bash
python eval_testA.py
python eval_testA.py --summary-only
python eval_testA.py --method global --out fixed.csv
python app.py --model rank_model_clip_dual_view_all_groups.pkl
```

`--method global`让自适应模型使用固定55/25/20权重，仍需CLIP编码图像。使用`--save-labels scenes.csv`保存场景分布后，可通过`--labels scenes.csv`复用。两种对照方式互斥。明细中的`center`、`full_frame`和`sharpness`记录实际融合权重。

单组目录和多组目录使用相同的图片规则。A集的GT照片参与排序，评测按文件名匹配真值，忽略扩展名大小写。也可用`--preferences`指定独立清单。无标注组只输出预测，不计入准确率。主体完整度仅在计算该信号的旧实验中输出。

### 复现场景自适应模型

在仓库根目录运行以下命令，使用新的导出目录。每轮留出一整组，用另外19组训练两个排序头。完成20轮后，用全部20组重新训练并保存模型。

```bash
python prepare_candidates.py testA data-dual/prepared --testa-gt
python clip_ranker.py --data-dir data-dual --scene-adaptive --cross-validate --out-model rank_model_clip_scene_adaptive_all_groups.pkl --cv-results results/leave_one_group_out_clip_scene_adaptive.csv
```

|留一组交叉验证|Top-1|Top-3|平均名次|
|---|---:|---:|---:|
|[固定55/25/20](results/leave_one_group_out_clip_dual_view.csv)|15/20|18/20|1.60|
|[CLIP场景自适应](results/leave_one_group_out_clip_scene_adaptive.csv)|16/20|18/20|1.55|

场景比例为人工预设，模型选择也参考了A集。Top-1多命中一组，仍需独立数据验证。可用`python evaluate_scene_weights.py`复现对照，或查看[场景识别对照结果](results/leave_one_group_out_scene_weights.json)。

## 数据与测试

`testA/`保存119张原图，`data/`保存历史划分清单、特征表、偏好对和人工场景标注。历史15＋5流程按清单引用原图。`testC/`单独保留，未参与正式训练。

```bash
python -m unittest discover
python test_contract.py
```

## 实验和历史版本

复现旧版手工特征模型时，运行`python prepare_legacy_data.py testA`可在新目录中生成训练和验证数据。参数与标注步骤见[独立数据目录](experiments/README.md#独立数据目录)。默认CLIP模型使用上文的`prepare_candidates.py`。

[实验说明](experiments/README.md)包括六种单视角消融实验、LLaVA复选、旧版手工模型和可选的OpenCV与绘图工具。正式训练默认使用场景自适应版，可通过`--dual-view`或`--motion-tilt`切换对照模型。
