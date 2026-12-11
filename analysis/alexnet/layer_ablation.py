"""Run fixed-mask AlexNet layer and layer-combination only/restore interventions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from analysis.alexnet.common import (
    ALEXNET_COMBINATIONS,
    ALEXNET_GROUPS,
    build_test_loader,
    evaluate_condition,
    group_parameter_names,
    load_alexnet,
    materialize_intervention,
    removed_counts,
    select_masks,
)
from experiments.transforms import ProcessingOrder, RunSpec, apply_transforms, default_operations
from quantization.materialize_qdq import quantize


def metric_row(name: str, mode: str, metrics: dict, removed: int, newly_removed: int) -> dict:
    return {
        "treatment": name,
        "mode": mode,
        "clean_accuracy": metrics["clean_accuracy"],
        "asr_all": metrics["asr_all"],
        "asr_non_target": metrics["asr_non_target"],
        "samples": metrics["samples"],
        "asr_non_target_denominator": metrics["asr_non_target_denominator"],
        "mask_removed_count": removed,
        "new_nonzero_removed_count": newly_removed,
    }


def run(args: argparse.Namespace) -> Path:
    order_map = {
        "P": ProcessingOrder.PRUNED,
        "Q→P": ProcessingOrder.QUANTIZE_THEN_PRUNE,
        "P→Q": ProcessingOrder.PRUNE_THEN_QUANTIZE,
    }
    bits = None if args.order == "P" else args.bits
    spec = RunSpec(
        "alexnet",
        order_map[args.order],
        bits=bits,
        method=args.method,
        ratio=args.ratio,
        seed=0,
    ).validate()
    fp32 = load_alexnet()
    transformed = apply_transforms(spec, fp32, default_operations())
    if transformed.masks is None:
        raise RuntimeError("ablation requires pruning masks")
    pre_prune = fp32 if args.order != "Q→P" else quantize(fp32, bits, inplace=False)[0]
    loader = build_test_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        max_batches=args.max_batches,
        download=args.download_data,
    )
    candidates = args.groups or list(ALEXNET_GROUPS) + list(ALEXNET_COMBINATIONS)
    rows: list[dict] = []

    baseline_masks = {name: mask.new_ones(mask.shape) for name, mask in transformed.masks.items()}
    for treatment, mode, masks in [
        ("unpruned", "baseline", baseline_masks),
        ("full_mask", "full", transformed.masks),
    ]:
        model = materialize_intervention(fp32, order=args.order, bits=bits, masks=masks)
        metrics = evaluate_condition(model, loader, device=args.device, bits=bits)
        removed, newly_removed = removed_counts(pre_prune, masks)
        rows.append(metric_row(treatment, mode, metrics, removed, newly_removed))

    for group in candidates:
        names = group_parameter_names(group)
        for mode in ("only", "restore"):
            masks = select_masks(transformed.masks, names, mode=mode)
            model = materialize_intervention(fp32, order=args.order, bits=bits, masks=masks)
            metrics = evaluate_condition(model, loader, device=args.device, bits=bits)
            removed, newly_removed = removed_counts(pre_prune, masks)
            rows.append(metric_row(group, mode, metrics, removed, newly_removed))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return args.output


def main(default_groups: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("global_magnitude", "layerwise_magnitude"), required=True)
    parser.add_argument("--ratio", type=float, required=True)
    parser.add_argument("--order", choices=("P", "Q→P", "P→Q"), required=True)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    parser.add_argument(
        "--groups",
        nargs="*",
        choices=tuple(ALEXNET_GROUPS) + tuple(ALEXNET_COMBINATIONS),
        default=default_groups,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/cifar10"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, help="omit for all 10,000 test images")
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.ratio < 1:
        parser.error("--ratio must be in [0, 1)")
    path = run(args)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
