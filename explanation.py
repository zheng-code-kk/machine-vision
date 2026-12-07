import os

def generate_explanation(scene: str, features_df: pd.DataFrame, best_image_path: str) -> str:
    best_row = features_df.iloc[0]
    second_row = features_df.iloc[1] if len(features_df) > 1 else None
    
    best_name = os.path.basename(best_image_path)
    
    reason = f"本组判定为【{scene}】场景。推荐保留 {best_name}。"
    
    if second_row is not None:
        # 简单比对一下最高分和次高分的特征差异
        diff_sharp = best_row["sharpness"] - second_row["sharpness"]
        diff_exp = best_row["exposure"] - second_row["exposure"]
        
        details = []
        if diff_sharp > 5:
            details.append("清晰度更高")
        if diff_exp > 5:
            details.append("曝光更为合理")
            
        if details:
            reason += f"相比次优图片，该图在{'、'.join(details)}方面表现更出色。"
        else:
            reason += "该图在各项技术指标上表现综合最优。"
    else:
        reason += "该图是组内唯一的候选照片。"
        
    return reason

# 第二阶段扩展建议：在这里接入大模型 API（复用你发的那段代码）
# 把 reason 作为一个基础事实，交给大模型润色，或者生成图像提示词