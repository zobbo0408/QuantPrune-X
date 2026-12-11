"""Run only the predefined VGG16 multi-layer only/restore interventions."""
from analysis.vgg16.common import VGG16_COMBINATIONS
from analysis.vgg16.layer_ablation import main


if __name__ == "__main__":
    main(default_groups=list(VGG16_COMBINATIONS))
