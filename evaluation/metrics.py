"""A集和留出组共用的名次与命中数计算。"""

from core.pipeline import run_pipeline


def evaluate_group(group, preferred, model_path, prepared, **options):
    result = run_pipeline(str(group), model_path=model_path, prepared=prepared, llava_model=None, **options)
    if "error" in result:
        raise ValueError(f"{group.name}评测失败：{result['error']}")
    if preferred is None:
        return result, None
    for rank, item in enumerate(result["raw_scores"], 1):
        if item["image_name"] == preferred:
            return result, rank
    raise ValueError(f"{group.name}的GT未参与排序")


def topk_hits(ranks):
    return {k: sum(rank <= k for rank in ranks) for k in (1, 3)}
