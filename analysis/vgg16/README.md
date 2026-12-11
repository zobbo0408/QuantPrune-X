# VGG16 QCB pruning analysis

This directory contains the reproducible VGG16 analysis workflow. Run every
command from the repository root with `PYTHONPATH=src:.`.

## Workflow

1. `ratio_sweep.toml` and `ratio_sweep.py`: broad 5% to 95% Global/Layer-wise matrix.
2. `mask_analysis.py`: per-layer pruning, quantization zeros and removed energy.
3. `layer_ablation.py`: fixed-mask `only` and `restore` layer/block interventions.
4. `combination_ablation.py`: VGG16 block and candidate-layer combinations.
5. `defense_sweep.py`: user-selected fine sweep after the broad result is inspected.
6. `diagnostics.py`: prediction distributions and block/FC activation drift.

The fine-sweep ratios are intentionally required rather than fixed in advance.

## VGG16 groups

- Atomic layers: `b1c1` through `b5c3`, `fc1`, `fc2`, `fc3`
- Blocks: `block1` through `block5`
- Candidate combinations: `block4_block5`, `block5_fc`,
  `block4_block5_fc`, `b4c3_b5c1`, `b4c3_b5c3`, and
  `b4c3_b5c1_b5c3`

## Broad sweep

```bash
PYTHONPATH=src:. uv run --locked python src/run_experiments.py \
  analysis/vgg16/ratio_sweep.toml

PYTHONPATH=src:. uv run --locked python analysis/vgg16/ratio_sweep.py
```

## Mask analysis

```bash
PYTHONPATH=src:. uv run --locked python analysis/vgg16/mask_analysis.py
```

## Pilot ablation example

Replace the ratio, order and groups after inspecting the broad sweep.

```bash
PYTHONPATH=src:. uv run --locked python analysis/vgg16/layer_ablation.py \
  --method global_magnitude --ratio 0.70 --order 'Q→P' --bits 8 \
  --groups block1 block2 block3 block4 block5 fc_all b4c3 b5c1 b5c3 \
  --max-batches 4 \
  --output artifacts/analysis/vgg16/ablation/pilot.csv
```

Omit `--max-batches` only after the pilot identifies useful interventions.

## Combination experiment example

```bash
PYTHONPATH=src:. uv run --locked python analysis/vgg16/combination_ablation.py \
  --method global_magnitude --ratio 0.70 --order 'Q→P' --bits 8 \
  --max-batches 4 \
  --output artifacts/analysis/vgg16/ablation/combinations_pilot.csv
```

## Fine defense sweep example

The ratios below are examples. Select the center and neighboring values from
the best broad-sweep condition.

```bash
PYTHONPATH=src:. uv run --locked python analysis/vgg16/defense_sweep.py \
  --ratios 0.65 0.675 0.70 0.725 0.75 \
  --method global_magnitude \
  --restore-groups block1 block2 early_blocks \
  --output analysis/vgg16/report/data/defense_ratio_sweep.csv
```

## Final diagnostics example

```bash
PYTHONPATH=src:. uv run --locked python analysis/vgg16/diagnostics.py \
  --order 'Q→P' --bits 8 --ratio 0.70 \
  --groups block1 block2 early_blocks --intervention-mode restore \
  --output analysis/vgg16/report/data/final_diagnostics
```

Prediction diagnostics use the full test set unless `--max-batches` is set.
Activation drift uses the first two batches by default.
