"""Measure AlexNet masks, quantization zeros and removed L2 energy without evaluation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from analysis.alexnet.common import ALEXNET_GROUPS, load_alexnet
from pruning.common import prune_model
from quantization.materialize_qdq import quantize


RATIOS = tuple(value / 100 for value in range(5, 100, 5))
METHODS = ("global_magnitude", "layerwise_magnitude")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyse(
    output: Path,
    *,
    ratios: tuple[float, ...] = RATIOS,
    methods: tuple[str, ...] = METHODS,
) -> tuple[Path, Path]:
    fp32 = load_alexnet()
    fp32_params = dict(fp32.named_parameters())
    layer_rows: list[dict] = []
    overlap_rows: list[dict] = []

    for bits in (None, 8, 4):
        source = fp32 if bits is None else quantize(fp32, bits, inplace=False)[0]
        source_params = dict(source.named_parameters())
        representation = "fp32" if bits is None else f"int{bits}_qdq"
        quant_zero = {
            name: fp32_params[name].detach().eq(0) if bits is None else values.detach().eq(0)
            for name, values in source_params.items()
            if name in fp32_params and values.ndim >= 2
        }
        for method in methods:
            for ratio in ratios:
                _, masks, _ = prune_model(source, method, ratio, inplace=False)
                all_removed = torch.cat([(~mask.cpu().bool()).flatten() for mask in masks.values()])
                all_qzero = torch.cat([quant_zero[name].cpu().flatten() for name in masks])
                both = int((all_removed & all_qzero).sum().item())
                union = int((all_removed | all_qzero).sum().item())
                overlap_rows.append({
                    "representation": representation,
                    "method": method,
                    "ratio": ratio,
                    "pruned_count": int(all_removed.sum().item()),
                    "preexisting_zero_count": int(all_qzero.sum().item()),
                    "intersection_count": both,
                    "jaccard": 0.0 if union == 0 else both / union,
                })
                for alias, (name,) in ALEXNET_GROUPS.items():
                    values = source_params[name].detach().cpu()
                    mask = masks[name].detach().cpu().bool()
                    removed = ~mask
                    nonzero_removed = removed & values.ne(0)
                    total_energy = float(values.square().sum().item())
                    removed_energy = float(values[removed].square().sum().item())
                    layer_rows.append({
                        "representation": representation,
                        "method": method,
                        "ratio": ratio,
                        "layer": alias,
                        "parameter": name,
                        "numel": values.numel(),
                        "original_zero_pct": 100.0 * float(values.eq(0).sum().item()) / values.numel(),
                        "mask_removed_pct": 100.0 * float(removed.sum().item()) / values.numel(),
                        "new_nonzero_removed_pct": 100.0 * float(nonzero_removed.sum().item()) / values.numel(),
                        "removed_l2_energy_pct": 0.0 if total_energy == 0 else 100.0 * removed_energy / total_energy,
                    })

    layer_path = output / "layer_mask_stats.csv"
    overlap_path = output / "prune_quant_overlap.csv"
    write_csv(layer_path, layer_rows)
    write_csv(overlap_path, overlap_rows)
    return layer_path, overlap_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("analysis/alexnet/report/data"))
    parser.add_argument("--ratios", type=float, nargs="+", default=RATIOS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    if any(not 0 <= ratio < 1 for ratio in args.ratios):
        parser.error("all --ratios values must be in [0, 1)")
    layer_path, overlap_path = analyse(
        args.output,
        ratios=tuple(args.ratios),
        methods=tuple(args.methods),
    )
    print(f"wrote {layer_path}")
    print(f"wrote {overlap_path}")


if __name__ == "__main__":
    main()
