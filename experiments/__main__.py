"""单视角消融实验入口。"""

from core.clip_ranker import main
from experiments.ablations import add_options

if __name__ == "__main__":
    main(experiment_options=add_options)
