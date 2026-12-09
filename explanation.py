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
        try:
            # 匹配数据
            best_row = feats_df[feats_df['image_name'].apply(lambda x: x in best_item['image_path'])].iloc[0]
            second_path = results[1]['image_path']
            second_row = feats_df[feats_df['image_name'].apply(lambda x: x in second_path)].iloc[0]
            
            # 计算差异，找出优势项
            details = []
            
            # 1. 清晰度
            if best_row['sharpness'] > second_row['sharpness'] * 1.05:
                details.append("对焦与清晰度更为锐利")
                
            # 2. 曝光
            if best_row['exposure'] > second_row['exposure'] + 0.05:
                details.append("曝光更为通透，画面没有死黑或过曝")
                
            # 3. 构图中心度
            if best_row['center_saliency'] > second_row['center_saliency'] + 0.05:
                details.append("主体在画面中的比例与居中程度更吸引眼球")
                
            # 4. 色彩
            if best_row['colorfulness'] > second_row['colorfulness'] + 0.02:
                details.append("色彩更加饱满生动，视觉冲击力更强")
                
            # 组合理由
            if details:
                reason += f"相比其他备选图，该照片在{'、'.join(details[:2])}方面表现更优。"
            else:
                score_diff = best_item["score"] - results[1]["score"]
                reason += f"该图在综合评价函数中得分最高（领先 {score_diff:.2f} 分），整体无明显短板。"
                
        except Exception as e:
            # 如果特征对比出错（比如列名不对），回退到基础理由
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