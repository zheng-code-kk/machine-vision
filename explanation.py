# explanation.py
import os
import pandas as pd

def generate_explanation(scene: str, results: list, best_image_path: str, feats_df: pd.DataFrame = None) -> str:
    best_item = results[0]
    best_name = os.path.basename(best_image_path)
    
    # 基础理由：场景识别
    reason = f"本组主要识别为【{scene}】场景。推荐保留 {best_name}。"
    
    # 如果有特征数据，进行多维度的细节对比
    if feats_df is not None and len(results) > 1:
        # 找到最佳图和次优图的特征行
        try:
            best_name = best_item.get('image_name', os.path.basename(best_item['image_path']))
            second_item = results[1]
            second_name = second_item.get('image_name', os.path.basename(second_item['image_path']))
            best_row = feats_df.loc[feats_df['image_name'].eq(best_name)].iloc[0]
            second_row = feats_df.loc[feats_df['image_name'].eq(second_name)].iloc[0]
            
            # 计算差异，找出优势项
            details = []
            
            # 1. 检查清晰度 (sharpness)
            if best_row['sharpness'] > second_row['sharpness'] * 1.05:
                details.append("对焦与清晰度更为锐利")
                
            # 2. 检查曝光 (exposure)
            if best_row['exposure'] > second_row['exposure'] + 0.05:
                details.append("曝光更为通透，画面没有死黑或过曝")
                
            # 3. 检查构图中心度 (center_saliency)
            if best_row['center_saliency'] > second_row['center_saliency'] + 0.05:
                details.append("主体在画面中的比例与居中程度更吸引眼球")
                
            # 4. 检查色彩 (colorfulness)
            if best_row['colorfulness'] > second_row['colorfulness'] + 0.02:
                details.append("色彩更加饱满生动，视觉冲击力更强")
                
            # 组合理由
            if details:
                reason += f"相比其他备选图，该照片在{'、'.join(details[:2])}方面表现更优。" # 只取最显著的两个优点
            else:
                score_diff = best_item["score"] - results[1]["score"]
                reason += f"该图在综合评价函数中得分最高（领先 {score_diff:.2f} 分），整体无明显短板。"
                
        except (KeyError, IndexError, TypeError, ValueError):
            # 如果特征对比出错，回退到基础理由
            pass
            
    # 结尾根据场景加点专业建议
    if scene == "人像":
        reason += " 建议保留此图，人物状态与面部完整性较好。"
    elif scene == "水面":
        reason += " 建议保留此图，水面反光与主体留白较为和谐。"
    elif scene == "森林":
        reason += " 建议保留此图，自然光影与绿色层次感更为丰富。"
    elif scene == "建筑":
        reason += " 建议保留此图，建筑线条与结构透视表现更佳。"
    elif scene == "物体":
        reason += " 建议保留此图，主体细节与边缘轮廓保留最完整。"
        
    return reason
