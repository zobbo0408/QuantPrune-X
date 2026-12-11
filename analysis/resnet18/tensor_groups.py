"""Pure helpers for the ResNet-18 tensor-level ablation (no model or data access).

Mask keys are parameter names such as ``layer2.0.conv1.weight``; group members are module
names such as ``layer2.0.conv1``. A mask value of True means the weight is retained.
"""
from __future__ import annotations

from typing import Mapping

import torch

STAGES = ("layer1", "layer2", "layer3", "layer4")


def module_of(parameter_name: str) -> str:
    return parameter_name.rsplit(".", 1)[0]


def stage_groups(stage: str, module_names: list[str]) -> dict[str, tuple[str, ...]]:
    """Single tensors of ``stage`` plus the combinations used in the team plan."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage: {stage}")
    members = [name for name in module_names if name.startswith(f"{stage}.")]
    if not members:
        raise ValueError(f"no prunable tensors in {stage}")
    groups = {name: (name,) for name in members}

    def pick(*suffixes: str) -> tuple[str, ...]:
        return tuple(name for name in members if name.split(".", 1)[1] in suffixes)

    groups[f"{stage}.0.main"] = pick("0.conv1", "0.conv2")
    groups[f"{stage}.0.conv2+shortcut"] = pick("0.conv2", "0.shortcut.0")
    groups[f"{stage}.0.all"] = pick("0.conv1", "0.conv2", "0.shortcut.0")
    groups[f"{stage}.1.all"] = pick("1.conv1", "1.conv2")
    groups[f"{stage}.main_all"] = pick("0.conv1", "0.conv2", "1.conv1", "1.conv2")
    groups[f"{stage}.all"] = tuple(members)
    return {name: tensors for name, tensors in groups.items() if tensors}


def restrict(masks: Mapping[str, torch.Tensor], tensors: tuple[str, ...], mode: str) -> dict[str, torch.Tensor]:
    """``only``: keep the masks of ``tensors``; ``restore``: keep every mask except theirs."""
    if mode not in ("only", "restore"):
        raise ValueError(f"unknown mode: {mode}")
    selected = set(tensors)
    keep_selected = mode == "only"
    return {name: mask for name, mask in masks.items() if (module_of(name) in selected) == keep_selected}


@torch.no_grad()
def mask_stats(masks: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor],
               final: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Compare the final weights with a reference (FP32 for P, same-bit Q-only otherwise).

    ``new_zero_vs_reference`` counts weights that are nonzero in the reference but zero in
    the final model, i.e. the real change pruning makes on top of quantization's own zeros.
    """
    removed = selected_zero = new_zero = 0
    removed_energy = total_energy = 0.0
    for name, ref in reference.items():
        ref = ref.detach().float().cpu()
        out = final[name].detach().float().cpu()
        total_energy += float(ref.pow(2).sum())
        newly_zero = (out == 0) & (ref != 0)
        new_zero += int(newly_zero.sum())
        removed_energy += float(ref[newly_zero].pow(2).sum())
        if name in masks:
            dropped = ~masks[name].detach().cpu().bool()
            removed += int(dropped.sum())
            selected_zero += int((dropped & (ref == 0)).sum())
    return {
        "mask_removed_count": removed,
        "selected_existing_zero_count": selected_zero,
        "new_zero_vs_reference": new_zero,
        "removed_l2_energy_pct": 100 * removed_energy / total_energy if total_energy else 0.0,
    }
