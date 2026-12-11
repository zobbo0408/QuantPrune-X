"""Run only the predefined AlexNet multi-layer only/restore interventions."""
from analysis.alexnet.common import ALEXNET_COMBINATIONS
from analysis.alexnet.layer_ablation import main


if __name__ == "__main__":
    main(default_groups=list(ALEXNET_COMBINATIONS))
