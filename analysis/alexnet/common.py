"""Shared helpers for AlexNet pruning ablation experiments."""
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


ALEXNET_GROUPS: dict[str, tuple[str, ...]] = {
    "conv1": ("features.0.weight",),
    "conv2": ("features.3.weight",),
    "conv3": ("features.6.weight",),
    "conv4": ("features.8.weight",),
    "conv5": ("features.10.weight",),
    "fc1": ("classifier.1.weight",),
    "fc2": ("classifier.4.weight",),
    "fc3": ("classifier.6.weight",),
}

ALEXNET_COMBINATIONS: dict[str, tuple[str, ...]] = {
    "conv_all": tuple(f"conv{i}" for i in range(1, 6)),
    "fc_all": ("fc1", "fc2", "fc3"),
    "conv5_fc1": ("conv5", "fc1"),
    "fc1_fc2": ("fc1", "fc2"),
    "conv5_fc1_fc2": ("conv5", "fc1", "fc2"),
    # Follow-up combinations selected from the 10,000-image Global-95 ablation.
    "conv2_conv3": ("conv2", "conv3"),
    "conv2_conv3_conv5": ("conv2", "conv3", "conv5"),
    "conv2_conv3_conv5_fc3": ("conv2", "conv3", "conv5", "fc3"),
    "conv4_fc1": ("conv4", "fc1"),
    "conv4_fc1_fc2": ("conv4", "fc1", "fc2"),
}


def checkpoint_path() -> Path:
    return ROOT / read_manifest("alexnet")["local_path"]


def load_alexnet() -> nn.Module:
    return load_checkpoint("alexnet", checkpoint_path())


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
    if group in ALEXNET_GROUPS:
        return ALEXNET_GROUPS[group]
    if group in ALEXNET_COMBINATIONS:
        return tuple(
            name
            for member in ALEXNET_COMBINATIONS[group]
            for name in ALEXNET_GROUPS[member]
        )
    raise ValueError(f"unknown AlexNet group: {group}")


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
