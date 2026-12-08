# explanation.py
import os

def generate_explanation(scene: str, results: list, best_image_path: str) -> str:
    best_item = results[0]
    best_name = os.path.basename(best_image_path)
    
    # 基础理由
    reason = f"本组主要识别为【{scene}】场景。推荐保留 {best_name}。"
    
    # 如果你有具体的特征差异（比如清晰度），可以取出来对比
    # 这里做一个简单的分数展示，如果你能拿到 feats 里的具体数据，可以写得更具体
    if len(results) > 1:
        second_item = results[1]
        score_diff = best_item["score"] - second_item["score"]
        reason += f"该图在场景偏好模型中得分最高（领先次优图 {score_diff:.2f} 分），综合视觉特征表现最优。"
        
    return reason