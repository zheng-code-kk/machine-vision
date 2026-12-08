# A 部分交付说明（算法模型）

> 面向组内交接：B 看第二节的接口，C 看第三节的调用方式，报告撰写看第五节。

## 一、交付清单

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `features.py` | 完成 | 图像 → 11 个数值特征，列名即接口契约 |
| `scene_classifier.py` | 完成并跑通 | CLIP 零样本 + 组级投票，输出软标签 |
| `ranker.py` | 完成 | 场景条件化排序模型 + `predict_scores` 接口 |
| `train.py` | 完成并跑通 | 一键训练，带数据校验与留一组交叉验证 |
| `extract_weights.py` | 完成并跑通 | 生成 `feature_weights.png` |
| `rank_model.pkl` | **待生成** | 需 B 的三份 CSV，一条命令即可产出 |
| `feature_weights.png` | **待生成** | 同上。仿真权重图保存在[历史版本](https://github.com/zheng-code-kk/machine-vision/tree/e25d4dcdcccbed3a1e58091514335625dfb158b2) |
| `scene_labels_testA.csv` | 已归档 | 测试集A的20组场景识别结果，可从上述历史版本获取 |
| `eval_testA.csv` | 已归档 | 20组链路自检明细，可从上述历史版本获取 |

## 二、B → A 的数据格式

`train_features.csv`：`group_id, image_name` + 特征列（列名见 `features.py` 的 `FEATURE_COLUMNS`）。
少几列不影响，`train.py` 会自动只用交集列。

`train_pairs.csv`：`group_id, winner, loser, label`，winner 填 GT 的文件名，label 恒为 1。

`train_scene_labels.csv`：`group_id, scene`，scene 取 `人像/风景/建筑/街拍/弱光`。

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
from scene_classifier import ClipSceneClassifier
from features import extract_folder
from ranker import load_model, predict_scores

clf = ClipSceneClassifier()
scene = dict(zip(["人像", "风景", "建筑", "街拍", "弱光"],
                 clf.image_probs(paths).mean(axis=0)))   # 组级软标签

feats = extract_folder(group_dir)
scores = predict_scores(feats, scene, model=load_model("rank_model.pkl"))
```

`scene` 直接传软标签 dict 即可，模型内部按概率加权，不需要 argmax。

## 四、目前跑出来的东西

**场景识别（测试集 A，20 组）**：风景 7、建筑 7、弱光 4、人像 2。
高置信度的组基本可信（A03 湖景 1.00、A06 清真寺 0.99、A13 建筑 0.99），低置信度组集中在两类：
- 光照暗但没有明确主体的（A07 林荫道 0.32、A14 日落 0.49），被弱光 prompt 吸走；
- 数据集里出现 5 类之外的物体特写（A04 是老式螺旋桨飞机），被判成弱光 0.41。

这两类恰好可以写进报告的“失败案例分析”。

**链路自检（测试集 A，20 组）**：Top-1 7/20、Top-3 16/20。
注意：跑这份自检的模型是**仿真数据**训出来的，只证明“场景识别 → 特征 → 打分 → 排序”整条链路通，不代表最终成绩。

**训练侧（仿真数据 15 组 / 91 张 / 76 对）**：留一组 CV pairwise 准确率 0.72 ± 0.35，Top-1 一致率 0.47。真实数据到位后以 `train_log.txt` 为准。

## 五、报告可直接引用的三段

**场景识别**：采用 CLIP（ViT-B/32）零样本方式，把五类场景构造成自然语言提示词集合，对组内照片逐张计算图文相似度，类别内对多条提示取 logit 均值后 softmax，再在组级对图片概率求平均，得到组级场景分布。输出保留软标签形式，用于表达“夜景人像”这类复合场景，避免硬分类误差向下游传导。

**排序模型**：设特征向量 \(\mathbf{x}\)、场景概率 \(\mathbf{p}\)，打分函数为
\(s(\mathbf{x}) = \mathbf{w}_{\text{global}}^{\top}\mathbf{x} + \sum_s p_s \mathbf{w}_s^{\top}\mathbf{x}\)。
训练信号为组内成对偏好（GT 胜其他），损失为 Bradley-Terry 对数损失加 L2 正则，Adam 优化，特征标准化。模型只有 \(d(1+S)\) 个参数（11 个特征、5 个场景共 66 个），是刻意选择：训练集仅 15 组、约 90 个偏好对，深度模型在此规模上必然过拟合。

**可解释性**：把每个场景的有效权重 \(\mathbf{w}_{\text{global}}+\mathbf{w}_s\) 拆出来做热力图，可以直接读出“哪个场景更看重哪个特征”。这一步不是为了好看，而是验证场景条件项确实学到了差异——如果各场景权重几乎一致，说明场景信号没有起作用，需要回查场景标签或正则强度。

## 六、环境备注

- `torch 2.15.0+cpu`、`transformers 5.26.0`。transformers 5.x 的 `get_image_features` 返回的是 `BaseModelOutputWithPooling` 而不是张量，代码里已做兼容（`_as_tensor`），换版本不会再炸。
- CLIP 权重约 600 MB，走 `HF_ENDPOINT=https://hf-mirror.com`，已缓存在本机 `~/.cache/huggingface`。
- 没网或没装 torch 时 `--method heuristic` 会自动兜底，输出里 `method` 列会标 `heuristic`，流水线不会断。
- 安装命令（清华源没有 cp313 的 torch，用阿里云源）：
  `pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple`
