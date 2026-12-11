"""Sweep a selected VGG16 defense region with optional layer/block restoration."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from analysis.vgg16.common import (
    VGG16_COMBINATIONS,
    VGG16_GROUPS,
    build_test_loader,
    evaluate_condition,
    group_parameter_names,
    load_vgg16,
    materialize_intervention,
    removed_counts,
    select_masks,
)
from experiments.transforms import ProcessingOrder, RunSpec, apply_transforms, default_operations
from quantization.materialize_qdq import quantize


ORDER_MAP = {
    "Q→P": ProcessingOrder.QUANTIZE_THEN_PRUNE,
    "P→Q": ProcessingOrder.PRUNE_THEN_QUANTIZE,
}


def row(order: str, bits: int, ratio: float | None, treatment: str, metrics: dict,
        removed: int, newly_removed: int) -> dict:
    return {
        "order": order,
        "bits": bits,
        "ratio": ratio,
        "treatment": treatment,
        "clean_accuracy": metrics["clean_accuracy"],
        "asr_all": metrics["asr_all"],
        "asr_non_target": metrics["asr_non_target"],
        "samples": metrics["samples"],
        "asr_non_target_denominator": metrics["asr_non_target_denominator"],
        "mask_removed_count": removed,
        "new_nonzero_removed_count": newly_removed,
    }


def run(args: argparse.Namespace) -> Path:
    fp32 = load_vgg16()
    loader = build_test_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        max_batches=args.max_batches,
        download=args.download_data,
    )
    rows: list[dict] = []
    operations = default_operations()

    for bits in args.bits:
        qdq, _ = quantize(fp32, bits, inplace=False)
        for order in args.orders:
            # The unpruned baseline is repeated by order so each comparison is self-contained.
            first_spec = RunSpec(
                "vgg16", ORDER_MAP[order], bits=bits,
                method=args.method, ratio=args.ratios[0], seed=0,
            ).validate()
            first = apply_transforms(first_spec, fp32, operations)
            ones = {name: mask.new_ones(mask.shape) for name, mask in first.masks.items()}
            baseline = materialize_intervention(fp32, order=order, bits=bits, masks=ones)
            metrics = evaluate_condition(baseline, loader, device=args.device, bits=bits)
            rows.append(row(order, bits, None, "q_only", metrics, 0, 0))

            for ratio in args.ratios:
                spec = RunSpec(
                    "vgg16", ORDER_MAP[order], bits=bits,
                    method=args.method, ratio=ratio, seed=0,
                ).validate()
                transformed = apply_transforms(spec, fp32, operations)
                pre_prune = qdq if order == "Q→P" else fp32
                interventions = {"full_mask": transformed.masks}
                for group in args.restore_groups:
                    interventions[f"restore_{group}"] = select_masks(
                        transformed.masks, group_parameter_names(group), mode="restore"
                    )
                for group in args.only_groups:
                    interventions[f"only_{group}"] = select_masks(
                        transformed.masks, group_parameter_names(group), mode="only"
                    )
                for treatment, masks in interventions.items():
                    model = materialize_intervention(fp32, order=order, bits=bits, masks=masks)
                    metrics = evaluate_condition(model, loader, device=args.device, bits=bits)
                    removed, newly_removed = removed_counts(pre_prune, masks)
                    rows.append(row(order, bits, ratio, treatment, metrics, removed, newly_removed))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return args.output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratios", type=float, nargs="+", required=True,
        help="ratios selected after inspecting the broad sweep",
    )
    parser.add_argument(
        "--method", choices=("global_magnitude", "layerwise_magnitude"),
        default="global_magnitude",
    )
    parser.add_argument(
        "--restore-groups", nargs="*",
        choices=tuple(VGG16_GROUPS) + tuple(VGG16_COMBINATIONS),
        default=(),
        help="optional atomic layers or block combinations to restore from each full mask",
    )
    parser.add_argument(
        "--only-groups", nargs="*",
        choices=tuple(VGG16_GROUPS) + tuple(VGG16_COMBINATIONS),
        default=(),
        help="optional atomic layers or block combinations on which to keep pruning only",
    )
    parser.add_argument("--bits", type=int, choices=(4, 8), nargs="+", default=(8, 4))
    parser.add_argument("--orders", choices=tuple(ORDER_MAP), nargs="+", default=tuple(ORDER_MAP))
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/cifar10"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, help="omit for all 10,000 test images")
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=Path("analysis/vgg16/report/data/defense_ratio_sweep.csv"),
    )
    args = parser.parse_args()
    if any(not 0 <= ratio < 1 for ratio in args.ratios):
        parser.error("all --ratios values must be in [0, 1)")
    path = run(args)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
