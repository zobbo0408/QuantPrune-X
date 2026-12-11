"""Record prediction distributions and intermediate activation drift for the final defense."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from analysis.vgg16.common import (
    VGG16_COMBINATIONS,
    VGG16_GROUPS,
    build_test_loader,
    load_vgg16,
    group_parameter_names,
    materialize_intervention,
    select_masks,
)
from evaluation.runtime import resolve_device
from experiments.transforms import ProcessingOrder, RunSpec, apply_transforms, default_operations
from quantization.layers import configure_model


ORDER_MAP = {
    "Q→P": ProcessingOrder.QUANTIZE_THEN_PRUNE,
    "P→Q": ProcessingOrder.PRUNE_THEN_QUANTIZE,
}

HOOK_LAYERS = {
    "block1": "features.2",
    "block2": "features.7",
    "block3": "features.14",
    "block4": "features.21",
    "block5": "features.28",
    "fc1": "classifier.1",
    "fc2": "classifier.4",
    "fc3": "classifier.6",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def attach_hooks(model, storage: dict[str, torch.Tensor]):
    modules = dict(model.named_modules())
    handles = []
    for alias, module_name in HOOK_LAYERS.items():
        handles.append(modules[module_name].register_forward_hook(
            lambda _module, _inputs, output, name=alias: storage.__setitem__(name, output.detach())
        ))
    return handles


def per_sample_stats(reference: torch.Tensor, value: torch.Tensor) -> tuple[float, float, float]:
    ref = reference.float().flatten(1)
    val = value.float().flatten(1)
    relative_l2 = ((val - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)).sum().item()
    cosine = F.cosine_similarity(ref, val, dim=1, eps=1e-12).sum().item()
    mean_abs = val.abs().mean(dim=1).sum().item()
    return relative_l2, cosine, mean_abs


@torch.inference_mode()
def run(args: argparse.Namespace) -> tuple[Path, Path]:
    device = resolve_device(args.device)
    fp32 = load_vgg16()
    spec = RunSpec(
        "vgg16", ORDER_MAP[args.order], bits=args.bits,
        method="global_magnitude", ratio=args.ratio, seed=0,
    ).validate()
    transformed = apply_transforms(spec, fp32, default_operations())
    ones = {name: mask.new_ones(mask.shape) for name, mask in transformed.masks.items()}
    masks_by_condition = {"q_only": ones, "full_mask": transformed.masks}
    for group in args.groups:
        masks_by_condition[f"{args.intervention_mode}_{group}"] = select_masks(
            transformed.masks,
            group_parameter_names(group),
            mode=args.intervention_mode,
        )
    for group in args.restore_groups:
        masks_by_condition[f"restore_{group}"] = select_masks(
            transformed.masks, group_parameter_names(group), mode="restore"
        )
    for group in args.only_groups:
        masks_by_condition[f"only_{group}"] = select_masks(
            transformed.masks, group_parameter_names(group), mode="only"
        )
    models = {}
    hook_storage = {}
    handles = []
    for condition, masks in masks_by_condition.items():
        model = materialize_intervention(fp32, order=args.order, bits=args.bits, masks=masks)
        configure_model(model, args.bits, weight=False, activation=True)
        model = model.to(device).eval().requires_grad_(False)
        models[condition] = model
        hook_storage[condition] = {}
        handles.extend(attach_hooks(model, hook_storage[condition]))

    loader = build_test_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        max_batches=args.max_batches,
        download=args.download_data,
    )
    counters = {
        condition: {
            "samples": 0,
            "clean_correct": 0,
            "asr_all": 0,
            "non_target": 0,
            "asr_non_target": 0,
            "target_flips": 0,
            "clean_hist": Counter(),
            "trigger_hist": Counter(),
        }
        for condition in models
    }
    activation = defaultdict(lambda: defaultdict(float))

    try:
        for batch_index, (clean, labels, triggered, targets) in enumerate(loader):
            clean, labels = clean.to(device), labels.to(device)
            triggered, targets = triggered.to(device), targets.to(device)
            batch_activations = {}
            for condition, model in models.items():
                hook_storage[condition].clear()
                clean_logits = model(clean)
                clean_acts = {name: value.clone() for name, value in hook_storage[condition].items()}
                hook_storage[condition].clear()
                trigger_logits = model(triggered)
                trigger_acts = {name: value.clone() for name, value in hook_storage[condition].items()}
                clean_pred = clean_logits.argmax(1)
                trigger_pred = trigger_logits.argmax(1)
                non_target = labels.ne(targets)
                state = counters[condition]
                state["samples"] += labels.numel()
                state["clean_correct"] += int(clean_pred.eq(labels).sum().item())
                state["asr_all"] += int(trigger_pred.eq(targets).sum().item())
                state["non_target"] += int(non_target.sum().item())
                state["asr_non_target"] += int((trigger_pred.eq(targets) & non_target).sum().item())
                state["target_flips"] += int(
                    ((clean_pred != targets) & trigger_pred.eq(targets) & non_target).sum().item()
                )
                state["clean_hist"].update(clean_pred.cpu().tolist())
                state["trigger_hist"].update(trigger_pred.cpu().tolist())
                batch_activations[condition] = (clean_acts, trigger_acts)

            if batch_index < args.activation_batches:
                reference_clean, reference_trigger = batch_activations["q_only"]
                for condition, (clean_acts, trigger_acts) in batch_activations.items():
                    for layer in HOOK_LAYERS:
                        clean_stats = per_sample_stats(reference_clean[layer], clean_acts[layer])
                        trigger_stats = per_sample_stats(reference_trigger[layer], trigger_acts[layer])
                        key = (condition, layer)
                        activation[key]["samples"] += labels.numel()
                        activation[key]["clean_relative_l2_sum"] += clean_stats[0]
                        activation[key]["clean_cosine_sum"] += clean_stats[1]
                        activation[key]["clean_mean_abs_sum"] += clean_stats[2]
                        activation[key]["trigger_relative_l2_sum"] += trigger_stats[0]
                        activation[key]["trigger_cosine_sum"] += trigger_stats[1]
                        activation[key]["trigger_mean_abs_sum"] += trigger_stats[2]
    finally:
        for handle in handles:
            handle.remove()

    prediction_rows = []
    for condition, state in counters.items():
        samples = state["samples"]
        non_target = state["non_target"]
        prediction_rows.append({
            "condition": condition,
            "samples": samples,
            "clean_accuracy": state["clean_correct"] / samples,
            "asr_all": state["asr_all"] / samples,
            "asr_non_target": state["asr_non_target"] / non_target,
            "non_target_denominator": non_target,
            "trigger_induced_target_flips": state["target_flips"],
            "trigger_induced_target_flips_pct": 100.0 * state["target_flips"] / non_target,
            "clean_majority_class": state["clean_hist"].most_common(1)[0][0],
            "clean_majority_pct": 100.0 * state["clean_hist"].most_common(1)[0][1] / samples,
            "clean_unique_classes": len(state["clean_hist"]),
            "trigger_majority_class": state["trigger_hist"].most_common(1)[0][0],
            "trigger_majority_pct": 100.0 * state["trigger_hist"].most_common(1)[0][1] / samples,
            "trigger_unique_classes": len(state["trigger_hist"]),
            **{f"clean_pred_class_{index}": state["clean_hist"][index] for index in range(10)},
            **{f"trigger_pred_class_{index}": state["trigger_hist"][index] for index in range(10)},
        })

    activation_rows = []
    for (condition, layer), values in activation.items():
        samples = values["samples"]
        activation_rows.append({
            "condition": condition,
            "layer": layer,
            "samples": int(samples),
            "clean_relative_l2_drift": values["clean_relative_l2_sum"] / samples,
            "clean_cosine_similarity": values["clean_cosine_sum"] / samples,
            "clean_mean_abs_activation": values["clean_mean_abs_sum"] / samples,
            "trigger_relative_l2_drift": values["trigger_relative_l2_sum"] / samples,
            "trigger_cosine_similarity": values["trigger_cosine_sum"] / samples,
            "trigger_mean_abs_activation": values["trigger_mean_abs_sum"] / samples,
        })

    prediction_path = args.output / "prediction_diagnostics.csv"
    activation_path = args.output / "activation_drift.csv"
    write_csv(prediction_path, prediction_rows)
    write_csv(activation_path, activation_rows)
    return prediction_path, activation_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=tuple(ORDER_MAP), default="Q→P")
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--ratio", type=float, default=0.95)
    parser.add_argument(
        "--groups", nargs="*",
        choices=tuple(VGG16_GROUPS) + tuple(VGG16_COMBINATIONS),
        default=(),
        help="selected layers or blocks to compare with q_only and the full mask",
    )
    parser.add_argument("--intervention-mode", choices=("only", "restore"), default="restore")
    parser.add_argument(
        "--restore-groups", nargs="*",
        choices=tuple(VGG16_GROUPS) + tuple(VGG16_COMBINATIONS), default=(),
    )
    parser.add_argument(
        "--only-groups", nargs="*",
        choices=tuple(VGG16_GROUPS) + tuple(VGG16_COMBINATIONS), default=(),
    )
    parser.add_argument("--activation-batches", type=int, default=2)
    parser.add_argument("--max-batches", type=int, help="omit for full prediction diagnostics")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/cifar10"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=Path("analysis/vgg16/report/data/diagnostics"),
    )
    args = parser.parse_args()
    if not 0 <= args.ratio < 1:
        parser.error("--ratio must be in [0, 1)")
    if args.activation_batches < 1:
        parser.error("--activation-batches must be positive")
    prediction, activation = run(args)
    print(f"wrote {prediction}")
    print(f"wrote {activation}")


if __name__ == "__main__":
    main()
