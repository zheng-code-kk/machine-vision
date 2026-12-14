"""先显示选片结果，按需生成LLaVA解读。"""

import argparse
from pathlib import Path

import gradio as gr

from core.llava_explainer import LLAVA_MODEL
from core.pipeline import add_explanation, run_pipeline
from core.project_paths import MODEL_PATH, ROOT_DIR

model_path = MODEL_PATH
prepared_input = False
llava_model = LLAVA_MODEL
local_only = True


def process_folder(folder_path):
    if not folder_path:
        return "请先输入文件夹路径", None, "", None, ""
    try:
        result = run_pipeline(str(ROOT_DIR / folder_path), model_path=model_path,
                              prepared=prepared_input, llava_model=None)
        if "error" in result:
            return result["error"], None, "", None, ""
        scene_text = f"识别场景：{result['scene']}\n排序模型：{model_path.name}"
        if "view_weights" in result:
            weights = result["view_weights"]
            scene_text += (f"\n中心裁剪{weights['center']:.1%}，完整画幅{weights['full_frame']:.1%}，"
                           f"全图清晰度{weights['sharpness']:.1%}")
    except Exception as exc:
        return f"运行出错：{exc}", None, "", None, ""
    return scene_text, result["best_image"], result["explanation"], result, ""


def explain_photo(result):
    """使用上一次的选片结果，不重复计算整组特征。"""
    if not result or llava_model is None:
        yield "请先完成选片。" if not result else "已关闭大模型。"
        return
    yield "正在分析首选照片，选片结果已可使用。"
    info = add_explanation(result, llava_model, local_only=local_only)["llava"]
    if info["status"] == "generated":
        yield info["reason"]
    else:
        yield f"未生成补充说明（{info['error']}）。选片理由仍可查看。"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动智能选片界面")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="排序模型路径，默认使用场景自适应双视角CLIP")
    parser.add_argument("--prepared", action="store_true", help="输入为已统一导出的照片目录")
    explanation = parser.add_mutually_exclusive_group()
    explanation.add_argument("--llava", nargs="?", const=LLAVA_MODEL, metavar="MODEL_OR_PATH",
                             help="指定LLaVA解释模型，允许下载缺失的权重。默认仅读取本地缓存")
    explanation.add_argument("--no-llava", action="store_true", help="关闭大模型解释，仅显示评分依据")
    args = parser.parse_args()
    model_path = args.model
    if not model_path.is_file():
        parser.error(f"找不到排序模型：{model_path}")
    print(f"选图模型：{model_path.resolve()}")
    prepared_input = args.prepared
    if args.llava:
        llava_model = args.llava
        local_only = False
    if args.no_llava:
        llava_model = None


with gr.Blocks(title="智能选片系统") as demo:
    gr.Markdown("# 智能选片系统")
    with gr.Row():
        with gr.Column():
            folder_input = gr.Textbox(label="输入测试组文件夹路径", placeholder="例如：./testA/A08")
            run_btn = gr.Button("开始选片", variant="primary")
            explanation_output = gr.Textbox(label="选片理由", lines=4, interactive=False)
            scene_output = gr.Textbox(label="场景与融合权重", lines=3, interactive=False)
            detail_btn = gr.Button("用LLaVA补充画面细节（可选）", visible=llava_model is not None)
            detail_output = gr.Textbox(label="画面细节", lines=3, interactive=False,
                                       visible=llava_model is not None)
        with gr.Column():
            image_output = gr.Image(label="首选照片", interactive=False)

    selection = gr.State()
    detail_event = detail_btn.click(fn=explain_photo, inputs=selection, outputs=detail_output)
    run_btn.click(fn=process_folder, inputs=folder_input, cancels=[detail_event],
                  outputs=[scene_output, image_output, explanation_output, selection, detail_output])


if __name__ == "__main__":
    demo.launch()
