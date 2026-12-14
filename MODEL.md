# 选片模型与验证结果

场景自适应双视角CLIP模型在`testA`的20组上做留一组交叉验证，每轮用19组训练。B集使用全部20组、99条偏好对重训的`models/scene_adaptive.pkl`。[B集选片运行方式](README.md#选片)

## 相关方法调研

### 成对偏好学习与排序

本项目把每组人工选中的图与同组其他候选组成偏好对。冻结的CLIP图像编码器分别提取中心裁剪和完整画幅的特征，再用Bradley–Terry成对损失和L2正则为每个视角训练一个线性排序模型。推理时，在组内分别标准化两个视角的排序分与全图清晰度，按整组CLIP场景概率混合五类预设权重后融合，再对检测到的运动拖影和画面倾斜轻量扣分。[Bradley与Terry，1952](https://doi.org/10.1093/biomet/39.3-4.324)、[Radford等，2021，CLIP](https://proceedings.mlr.press/v139/radford21a.html)

### 多模态大模型解释选片理由

[LLaVA](https://papers.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html)将视觉编码器与语言模型连接，通过视觉指令微调回答图像相关问题。此前的[前三张复选实验](results/leave_one_group_out_llava.json)发现模型容易偏向第一个位置。当前应用在排序完成时根据首选和第二名的各项加权分差直接给出理由。用户需要进一步查看画面细节时，才调用LLaVA-OneVision分析首选照片。生成失败时仍可查看首选和选片理由。[运行说明](README.md#llava选片解释)

### 留一组交叉验证

[场景自适应版](results/leave_one_group_out_clip_scene_adaptive.csv)的Top-1为16/20，Top-3为18/20，平均名次为1.55。[固定55/25/20版](results/leave_one_group_out_clip_dual_view.csv)分别为15/20、18/20和1.60。提升来自A08。场景权重是人工预设，A集同时用于方案比较，仍需独立数据验证。LLaVA解释不参与评测。

## 代码入口

`app.py`启动界面，`core.pipeline.run_pipeline`返回首选、前三名和各张照片的分数。`core/clip_ranker.py`负责训练、交叉验证及融合评分。排序头只拟合全局偏好，场景概率决定三个评分信号的融合比例。历史手工模型仍保留分场景参数。

批量评测使用`python -m evaluation.eval_testA`，交叉验证和重训见[复现步骤](README.md#复现场景自适应模型)。早期手工特征接口和对照实验见[实验说明](experiments/README.md)。
