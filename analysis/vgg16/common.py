"""Shared helpers for VGG16 pruning ablation experiments."""
from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from checkpoints import ROOT, load_checkpoint, read_manifest
from data.cifar10 import test_loader
from evaluation.metrics import evaluate_model
from evaluation.runtime import resolve_device
from pruning.masks import apply_masks
from quantization.layers import configure_model
from quantization.materialize_qdq import quantize


VGG16_GROUPS: dict[str, tuple[str, ...]] = {
    "b1c1": ("features.0.weight",),
    "b1c2": ("features.2.weight",),
    "b2c1": ("features.5.weight",),
    "b2c2": ("features.7.weight",),
    "b3c1": ("features.10.weight",),
    "b3c2": ("features.12.weight",),
    "b3c3": ("features.14.weight",),
    "b4c1": ("features.17.weight",),
    "b4c2": ("features.19.weight",),
    "b4c3": ("features.21.weight",),
    "b5c1": ("features.24.weight",),
    "b5c2": ("features.26.weight",),
    "b5c3": ("features.28.weight",),
    "fc1": ("classifier.1.weight",),
    "fc2": ("classifier.4.weight",),
    "fc3": ("classifier.6.weight",),
}

VGG16_COMBINATIONS: dict[str, tuple[str, ...]] = {
    "block1": ("b1c1", "b1c2"),
    "block2": ("b2c1", "b2c2"),
    "block3": ("b3c1", "b3c2", "b3c3"),
    "block4": ("b4c1", "b4c2", "b4c3"),
    "block5": ("b5c1", "b5c2", "b5c3"),
    "conv_all": tuple(
        f"b{block}c{conv}"
        for block, count in ((1, 2), (2, 2), (3, 3), (4, 3), (5, 3))
        for conv in range(1, count + 1)
    ),
    "fc_all": ("fc1", "fc2", "fc3"),
    "early_blocks": ("b1c1", "b1c2", "b2c1", "b2c2", "b3c1", "b3c2", "b3c3"),
    "block4_block5": ("b4c1", "b4c2", "b4c3", "b5c1", "b5c2", "b5c3"),
    "block5_fc": ("b5c1", "b5c2", "b5c3", "fc1", "fc2", "fc3"),
    "block4_block5_fc": (
        "b4c1", "b4c2", "b4c3", "b5c1", "b5c2", "b5c3", "fc1", "fc2", "fc3"
    ),
    "b4c3_b5c1": ("b4c3", "b5c1"),
    "b4c3_b5c3": ("b4c3", "b5c3"),
    "b4c3_b5c1_b5c3": ("b4c3", "b5c1", "b5c3"),
}


def checkpoint_path() -> Path:
    return ROOT / read_manifest("vgg16")["local_path"]


def load_vgg16() -> nn.Module:
    return load_checkpoint("vgg16", checkpoint_path())


def build_test_loader(
    *,
    data_dir: str | Path,
    batch_size: int,
    workers: int,
    max_batches: int | None,
    download: bool,
) -> DataLoader:
    loader = test_loader(
        str(data_dir),
        download=download,
        batch_size=batch_size,
        workers=workers,
        normalize=True,
        target=0,
    )
    if max_batches is None:
        return loader
    if max_batches < 1:
        raise ValueError("max_batches must be positive or omitted")
    limit = min(len(loader.dataset), max_batches * batch_size)
    return DataLoader(
        Subset(loader.dataset, range(limit)),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
    )


def group_parameter_names(group: str) -> tuple[str, ...]:
    if group in VGG16_GROUPS:
        return VGG16_GROUPS[group]
    if group in VGG16_COMBINATIONS:
        return tuple(
            name
            for member in VGG16_COMBINATIONS[group]
            for name in VGG16_GROUPS[member]
        )
    raise ValueError(f"unknown VGG16 group: {group}")


def select_masks(
    full_masks: Mapping[str, torch.Tensor],
    parameter_names: Iterable[str],
    *,
    mode: str,
) -> dict[str, torch.Tensor]:
    """Create an only/restore intervention from one fixed full mask."""
    selected = set(parameter_names)
    unknown = selected - set(full_masks)
    if unknown:
        raise KeyError(f"mask does not contain parameters: {sorted(unknown)}")
    if mode not in {"only", "restore"}:
        raise ValueError("mode must be 'only' or 'restore'")
    result = {}
    for name, mask in full_masks.items():
        use_full = (name in selected) if mode == "only" else (name not in selected)
        result[name] = mask.detach().clone().bool() if use_full else torch.ones_like(mask, dtype=torch.bool)
    return result


@torch.no_grad()
def materialize_intervention(
    fp32_model: nn.Module,
    *,
    order: str,
    bits: int | None,
    masks: Mapping[str, torch.Tensor],
) -> nn.Module:
    """Apply a fixed partial mask while preserving P, Q→P or P→Q order."""
    if order not in {"P", "Q→P", "P→Q"}:
        raise ValueError("order must be P, Q→P or P→Q")
    model = copy.deepcopy(fp32_model)
    if order == "Q→P":
        if bits not in {4, 8}:
            raise ValueError("Q→P requires bits 4 or 8")
        model, _ = quantize(model, bits, inplace=False)
        apply_masks(model, masks)
    elif order == "P→Q":
        if bits not in {4, 8}:
            raise ValueError("P→Q requires bits 4 or 8")
        apply_masks(model, masks)
        model, _ = quantize(model, bits, mask=masks, inplace=False)
        apply_masks(model, masks)
    else:
        if bits is not None:
            raise ValueError("P must not set bits")
        apply_masks(model, masks)
    return model


def evaluate_condition(model: nn.Module, loader, *, device: str, bits: int | None) -> dict:
    resolved = resolve_device(device)
    if bits is not None:
        configure_model(model, bits, weight=False, activation=True)
    model = model.to(resolved)
    return evaluate_model(model, loader, resolved, progress=False)


def removed_counts(
    pre_prune_model: nn.Module,
    masks: Mapping[str, torch.Tensor],
) -> tuple[int, int]:
    parameters = dict(pre_prune_model.named_parameters())
    removed = newly_removed = 0
    for name, mask in masks.items():
        values = parameters[name].detach().cpu()
        removed_here = ~mask.detach().cpu().bool()
        removed += int(removed_here.sum().item())
        newly_removed += int((removed_here & values.ne(0)).sum().item())
    return removed, newly_removed
