# A部分交付说明（算法模型）

场景自适应双视角CLIP模型在`testA`的20组上做留一组交叉验证，每轮用19组训练。B集使用全部20组、99条偏好对重训的`rank_model_clip_scene_adaptive_all_groups.pkl`。[B集选片运行方式](README.md#b集选片)

## 相关方法调研

### 成对偏好学习与排序

本项目把每组人工选中的图与同组其他候选组成偏好对。冻结的CLIP图像编码器分别提取中心裁剪和完整画幅的特征，再用Bradley–Terry成对损失和L2正则为每个视角训练一个线性排序模型。推理时，在组内分别标准化两个视角的排序分与全图清晰度，按整组CLIP场景概率混合五类预设权重后融合，再对检测到的运动拖影和画面倾斜轻量扣分。[Bradley与Terry，1952](https://doi.org/10.1093/biomet/39.3-4.324)、[Radford等，2021，CLIP](https://proceedings.mlr.press/v139/radford21a.html)

### 多模态大模型解释选片理由

[LLaVA](https://papers.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html)将视觉编码器与语言模型连接，通过视觉指令微调回答图像相关问题。此前的[前三张复选实验](results/leave_one_group_out_llava.json)发现模型容易偏向第一个位置。当前应用先用CLIP完成排序，再让LLaVA-OneVision只看首选照片，结合实际评分优势解释可见的构图或细节。解释失败时保留首选和评分依据。[运行说明](README.md#llava选片解释)

### 留一组交叉验证

[场景自适应版](results/leave_one_group_out_clip_scene_adaptive.csv)的Top-1为16/20，Top-3为18/20，平均名次为1.55。[固定55/25/20版](results/leave_one_group_out_clip_dual_view.csv)分别为15/20、18/20和1.60。提升来自A08。场景权重是人工预设，A集同时用于方案比较，仍需独立数据验证。LLaVA解释不参与评测。

以下为历史手工特征模型的交接说明。

> 面向组内交接：B 看第二节的接口，C 看第三节的调用方式，报告撰写看第五节。

## 一、交付清单

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `features.py` | 完成 | 图像 → 11 个数值特征，列名即接口契约 |
| `scene_classifier.py` | 完成并跑通 | CLIP 零样本 + 组级投票，输出软标签 |
| `ranker.py` | 完成 | 场景条件化排序模型 + `predict_scores` 接口 |
| `train.py` | 完成并跑通 | 一键训练，带数据校验与留一组交叉验证 |
| `extract_weights.py` | 完成并跑通 | 生成 `feature_weights.png` |
| `rank_model.pkl` | 已生成 | 用15个真实训练组重训，训练明细见`train_log.txt` |
| `feature_weights.png` | 按需生成 | 从当前模型导出，命令见下文 |
| `evaluate_val.py` | 已验证 | 按划分清单运行5组真实验证图 |

## 二、B → A 的数据格式

`train_features.csv`：`group_id, image_name` + 特征列（列名见 `features.py` 的 `FEATURE_COLUMNS`）。
少几列不影响，`train.py` 会自动只用交集列。

`train_pairs.csv`：`group_id, winner, loser, label`，winner 填 GT 的文件名，label 恒为 1。

`train_scene_labels.csv`：`group_id,scene,secondary_scene`。场景可选人像、水面、建筑、物体、森林。有次场景时按主场景0.7、次场景0.3训练，次场景留空时主场景权重为1.0。

三份凑齐后执行：

```bash
python train.py --features data/train_features.csv \
                --pairs data/train_pairs.csv \
                --labels data/train_scene_labels.csv \
                --out-model rank_model.pkl --log train_log.txt
python extract_weights.py --model rank_model.pkl --out feature_weights.png
```

`train_log.txt` 会记录超参、随机种子、留一组 CV 指标，直接对应作业里“可重复的训练细节”那条要求。

## 三、C 的调用方式

```python
from scene_classifier import get_scene_probs, probs_to_scene
from features import extract_folder
from ranker import load_model, predict_scores

probs, method = get_scene_probs(paths)
scene = probs_to_scene(probs) or None

feats = extract_folder(group_dir)
scores = predict_scores(feats, scene, model=load_model("rank_model.pkl"))
```

`scene`可传组级软标签；CLIP不可用时传`None`，使用全局排序权重。模型记录场景顺序，加载旧权重时会提示重新训练。

## 四、历史实验结果

**真实训练集**包含15组、88张图和73条组内偏好对，9组有主次场景。用新版场景定义和10项特征重训后，留一组交叉验证的组内成对准确率均值为80.72%，Top-1为8/15。

**留出验证集**由A04、A11、A17、A18和A20组成。CLIP场景识别和全局排序的Top-1与Top-3均为2/5。训练组的留一交叉验证使用人工场景标签。

## 五、历史模型的报告说明

**场景识别**：采用 CLIP（ViT-B/32）零样本方式，把五类场景构造成自然语言提示词集合，对组内照片逐张计算图文相似度，类别内对多条提示取 logit 均值后 softmax，再在组级对图片概率求平均，得到组级场景分布。输出保留软标签形式，用于表达“夜景人像”这类复合场景，避免硬分类误差向下游传导。

**排序模型**：设特征向量 \(\mathbf{x}\)、场景概率 \(\mathbf{p}\)，打分函数为
\(s(\mathbf{x}) = \mathbf{w}_{\text{global}}^{\top}\mathbf{x} + \sum_s p_s \mathbf{w}_s^{\top}\mathbf{x}\)。
训练信号为组内成对偏好（GT胜其他），损失为Bradley-Terry对数损失加L2正则，使用Adam优化和特征标准化。排序输入排除导出分辨率`megapixels`，模型有\(d(1+S)\)个参数（10个特征、5个场景共60个），用于控制15组、73条偏好对下的过拟合风险。

**可解释性**：把每个场景的有效权重 \(\mathbf{w}_{\text{global}}+\mathbf{w}_s\) 拆出来做热力图，可以直接读出“哪个场景更看重哪个特征”。这一步不是为了好看，而是验证场景条件项确实学到了差异——如果各场景权重几乎一致，说明场景信号没有起作用，需要回查场景标签或正则强度。

## 六、环境备注

- `torch 2.15.0+cpu`、`transformers 5.26.0`。transformers 5.x 的 `get_image_features` 返回的是 `BaseModelOutputWithPooling` 而不是张量，代码里已做兼容（`_as_tensor`），换版本不会再炸。
- CLIP 权重约 600 MB，走 `HF_ENDPOINT=https://hf-mirror.com`，已缓存在本机 `~/.cache/huggingface`。
- CLIP不可用时，选片流程使用全局排序权重，`method`记录为`global`。也可以显式指定`--method global`。
- 安装命令（清华源没有 cp313 的 torch，用阿里云源）：
  `pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple`
