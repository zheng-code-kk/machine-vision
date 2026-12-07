# pipeline.py
import os
import glob
import pandas as pd
# 引入 A 和 B 的模块（你要和 A、B 提前约定好函数名）
# from scene_classifier import classify_scene
# from feature_extractor import extract_features
# from rank_model import predict_scores

def run_pipeline(group_folder_path: str):
    """
    输入：一个包含多张图片的文件夹路径
    输出：dict，包含场景、最佳图片、Top3排序、理由
    """
    # 1. 获取所有图片路径
    image_paths = sorted(glob.glob(os.path.join(group_folder_path, "*.png")) + 
                         glob.glob(os.path.join(group_folder_path, "*.jpg")))
    if not image_paths:
        return {"error": "文件夹中没有图片"}

    # 2. 自动识别场景 (调用 A 的代码)
    # scene = classify_scene(group_folder_path) # A 提供的接口
    scene = "风景" # 假数据占位，等 A 写完替换

    # 3. 提取所有图片的特征 (调用 B 的代码)
    # features_df = extract_features(image_paths) # B 提供的接口
    # 假数据占位：假设特征表是这样的
    features_df = pd.DataFrame({
        "image_path": image_paths,
        "sharpness": [80, 60, 50, 90, 40], # 假数据
        "exposure": [70, 65, 60, 85, 50]   # 假数据
    })

    # 4. 给每张图打分并排序 (调用 A 的代码)
    # scores = predict_scores(features_df, scene) # A 提供的接口
    scores = [0.8, 0.5, 0.4, 0.9, 0.3] # 假数据
    
    features_df["score"] = scores
    features_df = features_df.sort_values(by="score", ascending=False).reset_index(drop=True)
    
    # 5. 选出最好的图片和 Top3
    best_image = features_df.iloc[0]["image_path"]
    top3_images = features_df.iloc[:3]["image_path"].tolist()

    # 6. 生成理由 (调用你自己写的 explanation.py)
    from explanation import generate_explanation
    explanation = generate_explanation(scene, features_df, best_image)

    return {
        "scene": scene,
        "best_image": best_image,
        "top3": top3_images,
        "explanation": explanation,
        "raw_scores": features_df.to_dict(orient="records")
    }

if __name__ == "__main__":
    # 测试用
    test_folder = "./data/val_groups/group_01"
    result = run_pipeline(test_folder)
    print(result)