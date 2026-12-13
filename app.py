# app.py
import argparse
from pathlib import Path

import gradio as gr
from pipeline import run_pipeline
from project_paths import MODEL_PATH, ROOT_DIR

model_path = MODEL_PATH
prepared_input = False

def process_folder(folder_path):
    if not folder_path:
        return "请先输入文件夹路径", None, ""
    
    try:
        result = run_pipeline(str(ROOT_DIR / folder_path), model_path=model_path, prepared=prepared_input)
        if "error" in result:
            return result["error"], None, ""
            
        # 返回展示内容
        scene_text = f"识别场景：{result['scene']}\n排序模型：{model_path.name}"
        best_img = result["best_image"]
        explanation = result["explanation"]
        
        return scene_text, best_img, explanation
    except Exception as e:
        return f"运行出错：{str(e)}", None, ""

with gr.Blocks(title="智能选片系统") as demo:
    gr.Markdown("# 📸 智能选片系统 - 第一阶段验收")
    
    with gr.Row():
        with gr.Column():
            folder_input = gr.Textbox(label="输入测试组文件夹路径", placeholder="例如: ./data/val_groups/group_01")
            run_btn = gr.Button("一键选片", variant="primary")
            
            scene_output = gr.Textbox(label="场景识别")
            explanation_output = gr.Textbox(label="选片理由", lines=4)
            
        with gr.Column():
            image_output = gr.Image(label="推荐保留的最佳原图")

    run_btn.click(
        fn=process_folder,
        inputs=[folder_input],
        outputs=[scene_output, image_output, explanation_output]
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动智能选片界面")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="排序模型路径，默认使用双视角CLIP")
    parser.add_argument("--prepared", action="store_true", help="输入为已统一导出的照片目录")
    args = parser.parse_args()
    model_path = args.model
    if not model_path.is_file():
        parser.error(f"找不到排序模型：{model_path}")
    print(f"选图模型：{model_path.resolve()}")
    prepared_input = args.prepared
    demo.launch()
