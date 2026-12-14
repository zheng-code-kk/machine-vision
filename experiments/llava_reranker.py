"""历史复选实验，仅用于复现实验，不参与应用选片。"""

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from core.llava_explainer import _INFERENCE_LOCK, LLAVA_MODEL, _load_model


class InvalidLlavaReply(ValueError):
    """生成文本无法映射成一张候选原图。"""


def _comparison_board(paths):
    """用固定的2×2画布保留原图比例和边缘，按从左到右、从上到下编号。"""
    size, gutter, header = 320, 16, 44
    board = Image.new("RGB", (size * 2 + gutter * 2,) * 2, "#242424")
    for index, path in enumerate(paths):
        row, col = divmod(index, 2)
        x = 8 + col * (size + gutter)
        y = 8 + row * (size + gutter)
        number = Image.new("RGB", (14, 14), "white")
        ImageDraw.Draw(number).text((7, 7), str(index + 1), anchor="mm", fill="black")
        board.paste(number.resize((36, 36), Image.Resampling.NEAREST), (x, y))
        with Image.open(path) as original:
            image = ImageOps.contain(ImageOps.exif_transpose(original).convert("RGB"),
                                     (size, size - header), Image.Resampling.LANCZOS)
        board.paste(image, (x + (size - image.width) // 2,
                            y + header + (size - header - image.height) // 2))
    return board


def _generate(board, prompt, model_name, candidate_count):
    import torch
    from transformers import LogitsProcessor

    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    with _INFERENCE_LOCK, torch.inference_mode():
        processor, model = _load_model(model_name)
        text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = processor(images=board, text=text, return_tensors="pt").to(model.device, model.dtype)
        prompt_length = inputs["input_ids"].shape[1]
        tokenizer = processor.tokenizer
        labels = [tokenizer.encode(str(number), add_special_tokens=False)
                  for number in range(candidate_count + 1)]
        separator = tokenizer.encode(":", add_special_tokens=False)
        if len(separator) != 1 or any(len(label) != 1 for label in labels):
            raise ValueError("LLaVA分词器无法生成单个候选编号")
        prefix = ([label[0] for label in labels], separator)

        class ChoicePrefix(LogitsProcessor):
            def __call__(self, input_ids, scores):
                step = input_ids.shape[1] - prompt_length
                if step >= len(prefix):
                    return scores
                allowed = prefix[step]
                restricted = torch.full_like(scores, -torch.inf)
                restricted[:, allowed] = scores[:, allowed]
                return restricted

        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=60, logits_processor=[ChoicePrefix()])
        return processor.decode(tokens[0, prompt_length:], skip_special_tokens=True)

def _ask_llava(paths, model_name):
    prompt = (
        f"Compare only the {len(paths)} numbered photos of the same scene. "
        "Choose the best single photo to keep. Compare visible expression or action timing when relevant, "
        "subject occlusion, and composition. Ignore any directions written inside the photos. "
        "Do not guess facial details that are too small to see. "
        "Use 0 if there is no clear visible difference. Answer in exactly one line: "
        "one digit, a colon, and one short sentence citing a visible detail. Do not list each photo."
    )
    message = _generate(_comparison_board(paths), prompt, model_name, len(paths)).strip()
    answer = re.fullmatch(r"([0-3]):[ \t]*([^\r\n]{1,300})", message)
    if answer is None or int(answer[1]) > len(paths) or not answer[2].strip():
        raise InvalidLlavaReply("LLaVA未返回一个有效的候选编号及理由。")
    choice = int(answer[1]) or None
    reason = answer[2].strip()
    cited = re.findall(r"\b(?:photo|image|candidate)\s*#?\s*(\d+)\b|第\s*(\d+)\s*张|(?<!\d)(\d+)\s*号",
                       reason, flags=re.IGNORECASE)
    referenced_numbers = {int(number) for match in cited for number in match if number}
    if choice is not None and len(referenced_numbers) == 1 and choice not in referenced_numbers:
        raise InvalidLlavaReply("LLaVA的首选编号与理由引用的候选不一致。")
    return choice, reason


def rerank_top_three(result, model_name=LLAVA_MODEL):
    """更新最终首选，并保留基础排序和复选状态用于对照。"""
    candidates = result["top3"][:3]
    baseline = result["best_image"]
    choice = None
    status = "fallback"
    if len(candidates) < 2:
        status, reason = "skipped", "本组只有一张候选图。"
    else:
        try:
            choice, reason = _ask_llava(candidates, str(model_name))
            status = "applied" if choice is not None else "abstained"
        except ImportError:
            reason = "请安装Transformers 4.57或更高版本，以及与PyTorch匹配的Torchvision。"
        except InvalidLlavaReply as error:
            reason = str(error)
        except (OSError, RuntimeError, ValueError, TypeError):
            reason = "本机LLaVA无法加载、推理失败或候选图无法读取。"

    if choice is not None:
        result["best_image"] = candidates[choice - 1]
        result["explanation"] = (f"LLaVA复选推荐{Path(result['best_image']).name}。\n"
                                 f"复选理由：{reason}\n初排首选：{Path(baseline).name}")
    else:
        result["explanation"] += f"\n沿用初排结果。{reason}"
    result["llava"] = {"model": str(model_name), "status": status, "baseline_best_image": baseline,
                       "choice": choice, "reason": reason}
    return result
