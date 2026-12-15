"""论文附录A的复现入口，导出训练组覆盖率实验的逐折结果。"""
import argparse
from pathlib import Path

from experiments.ablation_model import evaluate_coverage, load_groups, summarize_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data-dual"))
    parser.add_argument("--out", type=Path, default=Path("check_sampling.csv"))
    args = parser.parse_args()
    folds = evaluate_coverage(load_groups(args.data_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out, index=False)
    print(summarize_coverage(folds).to_string(index=False))


if __name__ == "__main__":
    main()
