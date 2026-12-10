# pipeline.py
import os
from pathlib import Path

# 1. 导入模块
from scene_classifier import ClipSceneClassifier
from features import attach_scores, ensure_same_images, extract_folder, list_images, rank_table
from project_paths import MODEL_PATH
from ranker import SCENES, load_model, predict_scores
from explanation import generate_explanation

# 全局缓存模型，避免每次跑一组图都要重新加载大模型
_GLOBAL_CLF = None
_GLOBAL_MODEL = None

def get_models():
    global _GLOBAL_CLF, _GLOBAL_MODEL
    if _GLOBAL_CLF is None:
        print("正在加载 CLIP 模型（全局只加载一次）...")
        _GLOBAL_CLF = ClipSceneClassifier()
    if _GLOBAL_MODEL is None:
        print(f"正在加载排序模型：{MODEL_PATH}...")
        _GLOBAL_MODEL = load_model(MODEL_PATH)
    return _GLOBAL_CLF, _GLOBAL_MODEL

def run_pipeline(group_folder_path: str, model_path: str | Path = MODEL_PATH):
    # CLIP 和特征表使用相同的候选图片规则，兼容大小写与 .jpeg。
    if not Path(group_folder_path).is_dir():
        return {"error": "文件夹中没有图片"}
    image_names = list_images(group_folder_path)
    image_paths = [os.path.join(group_folder_path, name) for name in image_names]
    if not image_paths:
        return {"error": "文件夹中没有图片"}
    if not Path(model_path).is_file():
        return {"error": f"找不到排序模型：{model_path}。请先运行train.py。"}

    # 获取全局模型
    clf, model = get_models()

    # 2. 自动识别场景
    # 计算组级别软标签：对每张图的概率求平均
    probs = clf.image_probs(image_paths).mean(axis=0)
    scene_dict = dict(zip(SCENES, probs))

    # 找出概率最高的那个场景，用于界面展示和生成理由
    top_scene = max(scene_dict, key=scene_dict.get)

    # 3. 提取特征并确认候选图一致。
    feats = extract_folder(group_folder_path)
    ensure_same_images(feats.get("image_name", []), image_names)

    # 4. 分数贴回产生它的特征行，输出图片名也从这一行读取。
    ranked = rank_table(attach_scores(feats, predict_scores(feats, scene_dict, model=model)))
    results = [
        {
            "image_path": os.path.join(group_folder_path, row.image_name),
            "image_name": row.image_name,
            "score": float(row.score),
        }
        for row in ranked.itertuples(index=False)
    ]

    # 获取最高分图片和前三名
    best_image_path = results[0]["image_path"]
    top3_images = [res["image_path"] for res in results[:3]]

    # 5. 生成理由
    # 把 feats 传进去，实现多样化解释
    explanation = generate_explanation(top_scene, results, best_image_path, feats_df=feats)

    return {
        "scene": top_scene,
        "scene_probs": scene_dict,
        "best_image": best_image_path,
        "top3": top3_images,
        "explanation": explanation,
        "raw_scores": results
    }
