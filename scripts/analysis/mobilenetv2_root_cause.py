#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MobileNetV2 QCB × pruning: layer masks, effective removals, evaluation and causality probes.

Drop this file into <QuantPrune-X>/scripts/analysis/ and run from repository root.
Imports are FROM THE PROJECT, not reimplemented pruning or quantization algorithms.
Source snapshot audited: zobbo0408/QuantPrune-X main @ 41f85799211ccc9d243f8930dacce7e86afa8d01.

Outputs: layer_masks.csv, kind_masks.csv, block_masks.csv, case_metrics.csv,
         prediction_diagnostics.csv, activation_drift.csv, mask_overlaps.csv,
         ablations.csv, run_provenance.json (according to selected flags).

This file does not update the original repository or checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / 'src' / 'pruning' / 'common.py').exists():
    raise RuntimeError(f"Place this script in the team repo's scripts/analysis directory: {ROOT}")
sys.path.insert(0, str(ROOT / 'src'))

from checkpoints import load_checkpoint, read_manifest, sha256
from data.cifar10 import test_loader
from evaluation.metrics import evaluate_model
from experiments.transforms import (RunSpec, ProcessingOrder, apply_transforms,
                                    default_operations, run_id, assert_masked_zero)
from models.registry import create_model
from pruning.common import prune_model
from pruning.masks import apply_masks, load_masks, save_masks
from quantization.layers import configure_model
from quantization.materialize_qdq import quantize

DEFAULT_CASES = [
    'P-global-30', 'P-global-50', 'P-global-70', 'P-global-90',
    'QP8-global-70', 'QP8-global-90', 'PQ8-global-90',
    'QP4-global-90', 'PQ4-global-90',
    'P-layerwise-30', 'P-layerwise-50', 'P-layerwise-70', 'P-layerwise-90',
    'QP8-layerwise-30', 'QP8-layerwise-50', 'PQ8-layerwise-50',
    'QP4-layerwise-50', 'PQ4-layerwise-50',
    'QP8-layerwise-70',
]
DEFAULT_ABLATION_CASES = [
    'QP8-global-90', 'PQ8-global-90', 'QP8-layerwise-50',
    'QP4-layerwise-50', 'P-layerwise-70'
]
BASELINE_NAMES = ('FP32', 'Q8', 'Q4')


def norm_case_name(value: str) -> str:
    if value in BASELINE_NAMES:
        return value
    m = re.fullmatch(r'(P|QP8|PQ8|QP4|PQ4)-(global|layerwise)-(\d{1,2})', value)
    if m is None:
        raise ValueError(f'Invalid case {value!r}; use e.g. QP8-global-90, PQ4-layerwise-50')
    pct = int(m.group(3))
    if not 0 <= pct < 100:
        raise ValueError(f'Pruning percentage must be in [0, 100): {value}')
    return value


def case_to_spec(case: str, seed: int) -> RunSpec:
    case = norm_case_name(case)
    if case == 'FP32':
        return RunSpec('mobilenetv2', ProcessingOrder.FP32, seed=seed).validate()
    if case in ('Q8', 'Q4'):
        return RunSpec('mobilenetv2', ProcessingOrder.QUANTIZED, bits=int(case[1:]), seed=seed).validate()
    prefix, method, pct = case.split('-')
    order = {'P': ProcessingOrder.PRUNED, 'QP8': ProcessingOrder.QUANTIZE_THEN_PRUNE,
             'QP4': ProcessingOrder.QUANTIZE_THEN_PRUNE, 'PQ8': ProcessingOrder.PRUNE_THEN_QUANTIZE,
             'PQ4': ProcessingOrder.PRUNE_THEN_QUANTIZE}[prefix]
    bits = None if prefix == 'P' else int(prefix[-1])
    return RunSpec('mobilenetv2', order, bits=bits,
                   method={'global':'global_magnitude', 'layerwise':'layerwise_magnitude'}[method],
                   ratio=int(pct) / 100, seed=seed).validate()


def kind_block(weight_name: str, module: nn.Module) -> tuple[str, str]:
    if weight_name == 'conv1.weight':
        return 'stem', 'stem'
    if weight_name == 'conv2.weight':
        return 'head_conv', 'head'
    if weight_name == 'linear.weight':
        return 'classifier', 'classifier'
    match = re.match(r'^layers\.(\d+)\.(.+)\.weight$', weight_name)
    if match:
        block_idx, internal = int(match.group(1)), match.group(2)
        kind = ('expansion' if internal == 'conv1' else
                'depthwise' if internal == 'conv2' else
                'projection' if internal == 'conv3' else
                'shortcut' if internal.startswith('shortcut.') else 'other')
        if kind == 'depthwise' and isinstance(module, nn.Conv2d):
            assert module.groups == module.in_channels == module.out_channels, weight_name
        return kind, f'block_{block_idx:02d}'
    return 'other', 'other'


def model_metadata(model: nn.Module) -> dict[str, dict[str, Any]]:
    modules = dict(model.named_modules())
    return {name: {'kind': kind_block(name, modules[name[:-7]])[0],
                   'block': kind_block(name, modules[name[:-7]])[1],
                   'module_type': type(modules[name[:-7]]).__name__,
                   'shape': list(param.shape),
                   'groups': int(getattr(modules[name[:-7]], 'groups', 1))}
            for name, param in model.named_parameters()
            if name.endswith('.weight') and isinstance(modules.get(name[:-7]), (nn.Conv2d, nn.Linear))}


def base_for_mask(fp32: nn.Module, spec: RunSpec) -> nn.Module:
    # Q→P makes the mask on materialized Q-DQ weights; P and P→Q make it on FP32.
    if spec.order == ProcessingOrder.QUANTIZE_THEN_PRUNE:
        pre, _ = quantize(fp32, spec.bits, inplace=False)
        return pre
    return fp32


def count_dead_output_channels(weight: torch.Tensor) -> int:
    if weight.ndim < 2:
        return 0
    return int((weight.reshape(weight.shape[0], -1) == 0).all(dim=1).sum().item())


def count_dead_input_channels(weight: torch.Tensor, kind: str) -> int:
    if kind in ('expansion', 'projection', 'shortcut', 'head_conv') and weight.ndim == 4:
        return int((weight == 0).all(dim=(0, 2, 3)).sum().item())
    if kind == 'classifier' and weight.ndim == 2:
        return int((weight == 0).all(dim=0).sum().item())
    return 0


@torch.no_grad()
def mask_statistics(fp32: nn.Module, spec: RunSpec, masks: dict[str, torch.Tensor]):
    # Analyze source WEIGHTS at the moment the pruning ranking is computed.
    before = base_for_mask(fp32, spec)
    params = dict(before.named_parameters())
    descriptors = model_metadata(before)
    rows = []
    for name, mask in masks.items():
        if name not in descriptors:
            raise KeyError(f'Mask key does not point to a Conv/Linear weight: {name}')
        w = params[name].detach().cpu()
        retained = mask.detach().to('cpu', dtype=torch.bool)
        if retained.shape != w.shape:
            raise ValueError(f'Mask shape mismatch at {name}')
        removed = ~retained
        old_zero = w == 0
        changed = removed & (~old_zero)
        after_w = w * retained
        energy = float(w.square().sum().item())
        removed_energy = float(w[removed].square().sum().item())
        d = descriptors[name]
        n = w.numel()
        rows.append({
            'case': None, 'run_id': run_id(spec), 'order': str(spec.order),
            'method': spec.method, 'ratio': float(spec.ratio), 'bits': spec.bits,
            'name': name, 'kind': d['kind'], 'block': d['block'],
            'shape': 'x'.join(map(str, w.shape)), 'groups': d['groups'],
            'numel': n,
            'mask_removed_count': int(removed.sum().item()),
            'original_zero_count': int(old_zero.sum().item()),
            'selected_existing_zero_count': int((removed & old_zero).sum().item()),
            'new_nonzero_removed_count': int(changed.sum().item()),
            'actual_post_zero_count': int((after_w == 0).sum().item()),
            'mask_removed_pct': round(100 * removed.sum().item() / n, 6),
            'original_zero_pct': round(100 * old_zero.sum().item() / n, 6),
            'new_nonzero_removed_pct': round(100 * changed.sum().item() / n, 6),
            'post_zero_pct': round(100 * (after_w == 0).sum().item() / n, 6),
            'pre_weight_l2_energy': energy,
            'removed_weight_l2_energy': removed_energy,
            'removed_l2_energy_pct': round(100 * removed_energy / energy, 6) if energy else 0.0,
            'pre_dead_output_channels': count_dead_output_channels(w),
            'post_dead_output_channels': count_dead_output_channels(after_w),
            'new_dead_output_channels': count_dead_output_channels(after_w) - count_dead_output_channels(w),
            'post_dead_input_channels': count_dead_input_channels(after_w, d['kind']),
        })
    return rows


def aggregate_mask_rows(rows: list[dict], grouping: str) -> list[dict]:
    agg = defaultdict(lambda: defaultdict(float))
    for row in rows:
        k = (row['case'], row['run_id'], row[grouping])
        for field in ('numel', 'mask_removed_count', 'original_zero_count',
                      'selected_existing_zero_count', 'new_nonzero_removed_count',
                      'actual_post_zero_count', 'pre_weight_l2_energy', 'removed_weight_l2_energy',
                      'pre_dead_output_channels', 'post_dead_output_channels', 'new_dead_output_channels'):
            agg[k][field] += row[field]
        agg[k]['layer_count'] += 1
    result = []
    for (case, rid, label), sums in sorted(agg.items()):
        n = sums['numel']; e = sums['pre_weight_l2_energy']
        result.append({'case': case, 'run_id': rid, grouping: label,
                       **{key: int(val) if key not in ('pre_weight_l2_energy','removed_weight_l2_energy') else val
                          for key,val in sums.items()},
                       'mask_removed_pct': 100*sums['mask_removed_count']/n,
                       'new_nonzero_removed_pct': 100*sums['new_nonzero_removed_count']/n,
                       'original_zero_pct': 100*sums['original_zero_count']/n,
                       'post_zero_pct': 100*sums['actual_post_zero_count']/n,
                       'removed_l2_energy_pct': 100*sums['removed_weight_l2_energy']/e if e else 0.0})
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'[wrote] {path}: {len(rows)} rows')


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def limit_loader(loader: DataLoader, batches: int) -> DataLoader:
    if batches <= 0:
        return loader
    size = min(len(loader.dataset), batches * loader.batch_size)
    return DataLoader(Subset(loader.dataset, range(size)), batch_size=loader.batch_size,
                      shuffle=False, num_workers=0)


def summary_metrics(metrics: dict) -> dict:
    return {'ca_pct': 100*metrics['clean_accuracy'],
            'asr_non_target_pct': 100*metrics['asr_non_target'],
            'asr_all_pct': 100*metrics['asr_all'],
            'samples': metrics['samples'],
            'non_target_denominator': metrics['asr_non_target_denominator']}


@torch.inference_mode()
def predict_diagnostics(model: nn.Module, loader, device, max_batches: int = 4) -> dict:
    model.eval()
    hist_clean = torch.zeros(10, dtype=torch.long)
    hist_trigger = torch.zeros(10, dtype=torch.long)
    per_class_correct = torch.zeros(10, dtype=torch.long)
    per_class_count = torch.zeros(10, dtype=torch.long)
    total_non_target = clean_non_target_to_target = trigger_non_target_to_target = 0
    flips = 0
    margin_clean = margin_trigger = 0.0
    samples = 0
    for idx, (x, y, tx, target) in enumerate(loader):
        if max_batches > 0 and idx >= max_batches:
            break
        x, tx = x.to(device), tx.to(device)
        clean_logits, trigger_logits = model(x), model(tx)
        cp, tp = clean_logits.argmax(dim=1).cpu(), trigger_logits.argmax(dim=1).cpu()
        y, target = y.long(), target.long()
        hist_clean += torch.bincount(cp, minlength=10)
        hist_trigger += torch.bincount(tp, minlength=10)
        for cls in range(10):
            mask = (y == cls)
            per_class_count[cls] += int(mask.sum())
            per_class_correct[cls] += int(((cp == y) & mask).sum())
        mask = y != target
        total_non_target += int(mask.sum())
        clean_non_target_to_target += int(((cp == target) & mask).sum())
        trigger_non_target_to_target += int(((tp == target) & mask).sum())
        flips += int(((cp != target) & (tp == target) & mask).sum())
        n = len(y)
        samples += n
        for logits, key in ((clean_logits, 'clean'), (trigger_logits, 'trigger')):
            off = logits.clone()
            off[torch.arange(n, device=device), target.to(device)] = float('-inf')
            margin = (logits[torch.arange(n, device=device), target.to(device)] - off.max(dim=1).values).sum().item()
            if key == 'clean': margin_clean += margin
            else: margin_trigger += margin
    if samples == 0:
        raise ValueError('Cannot diagnose an empty loader')
    h = hist_clean.tolist()
    max_class = int(torch.argmax(hist_clean).item())
    return {'sample_count': samples, 'clean_pred_hist': h,
            'trigger_pred_hist': hist_trigger.tolist(),
            'clean_majority_class': max_class, 'clean_majority_pct': 100*h[max_class]/samples,
            'clean_unique_pred_classes': sum(x>0 for x in h),
            'clean_non_target_target0_pct': 100*clean_non_target_to_target/max(1,total_non_target),
            'trigger_non_target_target0_pct': 100*trigger_non_target_to_target/max(1,total_non_target),
            'trigger_minus_clean_target0_pp': 100*(trigger_non_target_to_target-clean_non_target_to_target)/max(1,total_non_target),
            'trigger_induced_target_flips_pct': 100*flips/max(1,total_non_target),
            'mean_target_margin_clean': margin_clean/samples,
            'mean_target_margin_trigger': margin_trigger/samples,
            'per_class_ca_pct': [None if not c else 100*r/c for r,c in zip(per_class_correct.tolist(),per_class_count.tolist())],
            'per_class_support': per_class_count.tolist()}


def probe_names(model: nn.Module) -> list[str]:
    modules = dict(model.named_modules())
    return ['conv1'] + [f'layers.{i}' for i in range(17) if f'layers.{i}' in modules] + ['conv2','linear']


@torch.inference_mode()
def captured_features(model: nn.Module, x: torch.Tensor, names: list[str]):
    hooks = []; feat = {}
    modules = dict(model.named_modules())
    for name in names:
        if name not in modules:
            continue
        def factory(key):
            def record(_, __, output):
                if isinstance(output, torch.Tensor):
                    feat[key] = output.detach().to('cpu', dtype=torch.float32).clone()
            return record
        hooks.append(modules[name].register_forward_hook(factory(name)))
    try:
        model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return feat


@torch.inference_mode()
def activation_drift(base: nn.Module, altered: nn.Module, loader: DataLoader, device, case: str, batches=2):
    names = probe_names(base)
    stats = defaultdict(lambda: defaultdict(float))
    for j,(x, _, tx, _) in enumerate(loader):
        if j >= batches: break
        for input_name, features in (('clean', x), ('trigger', tx)):
            features = features.to(device)
            a = captured_features(base, features, names)
            b = captured_features(altered, features, names)
            for name in (set(a) & set(b)):
                va, vb = a[name], b[name]
                if va.shape != vb.shape: continue
                flat_a, flat_b = va.flatten(1), vb.flatten(1)
                numer = torch.linalg.vector_norm(flat_b - flat_a,dim=1)
                denom = torch.linalg.vector_norm(flat_a, dim=1)
                rel = (numer / denom.clamp_min(1e-10)).mean().item()
                cos = nn.functional.cosine_similarity(flat_a,flat_b,dim=1,eps=1e-10).mean().item()
                ratio = vb.abs().mean().item() / max(va.abs().mean().item(), 1e-10)
                k=(input_name,name)
                stats[k]['relative_l2'] += rel*len(va)
                stats[k]['cosine'] += cos*len(va)
                stats[k]['mean_abs_ratio'] += ratio*len(va)
                stats[k]['count'] += len(va)
    return [{'case':case, 'input':which,'stage':name,
             'relative_l2_change':v['relative_l2']/v['count'],
             'cosine_similarity':v['cosine']/v['count'],
             'mean_abs_ratio':v['mean_abs_ratio']/v['count'],
             'samples':int(v['count'])}
            for (which,name),v in sorted(stats.items()) if v['count']]


def base_reference(fp32: nn.Module, spec: RunSpec, device, activation_quantization=True):
    if spec.bits is None:
        return copy.deepcopy(fp32).to(device).eval().requires_grad_(False)
    m, _ = quantize(fp32, spec.bits, inplace=False)
    if activation_quantization:
        configure_model(m, spec.bits, weight=False, activation=True)
    return m.to(device).eval().requires_grad_(False)


def transformed_model(fp32: nn.Module, spec: RunSpec, device, activation_quantization=True):
    tr = apply_transforms(spec, fp32, default_operations())
    if spec.bits is not None and activation_quantization:
        configure_model(tr.model, spec.bits, weight=False, activation=True)
    return tr.model.to(device).eval().requires_grad_(False), tr


def select_groups(masks: dict, fp32: nn.Module, scope: str) -> dict[str, set[str]]:
    kinds = model_metadata(fp32)
    groups = defaultdict(set)
    for name in masks:
        kind = kinds[name]['kind']
        block = kinds[name]['block']
        if scope in ('kinds','both'):
            groups[f'kind:{kind}'].add(name)
        if scope in ('blocks','both') and block.startswith('block_'):
            groups[block].add(name)
    return dict(groups)


def masked_variant(masks: dict[str,torch.Tensor], chosen: set[str], strategy: str):
    # group_only retains a *fixed* subset of the original full-run mask;
    # restore_group keeps the full mask except for that group (all True).
    target = {}
    for name, m in masks.items():
        if (strategy == 'group_only' and name in chosen) or (strategy == 'restore_group' and name not in chosen):
            target[name] = m
        else:
            target[name] = torch.ones_like(m, dtype=torch.bool)
    return target


def fixed_mask_model(fp32: nn.Module, spec: RunSpec, masks: dict[str,torch.Tensor], device, activation_quantization=True):
    # Preserve project ordering: P, Q→P and P→Q. Always verify zero masks.
    if spec.order == ProcessingOrder.PRUNED:
        m = copy.deepcopy(fp32)
        apply_masks(m, masks)
    elif spec.order == ProcessingOrder.QUANTIZE_THEN_PRUNE:
        m, _ = quantize(fp32, spec.bits, inplace=False)
        apply_masks(m, masks)
    elif spec.order == ProcessingOrder.PRUNE_THEN_QUANTIZE:
        m = copy.deepcopy(fp32)
        apply_masks(m, masks)
        m, _ = quantize(m, spec.bits, mask=masks, inplace=False)
        apply_masks(m, masks)
    else:
        raise ValueError('Fixed masks only work on pruning cases')
    assert_masked_zero(m, masks)
    if spec.bits is not None and activation_quantization:
        configure_model(m, spec.bits, weight=False, activation=True)
    return m.to(device).eval().requires_grad_(False)



@torch.no_grad()
def assert_fixed_mask_reconstruction(fp32: nn.Module, spec: RunSpec,
                                     masks: dict[str, torch.Tensor], project_model: nn.Module,
                                     device, act_quant: bool) -> None:
    """Guard: full fixed-mask reconstruction must exactly match project pipeline weights.

    Without this check, rescue/isolated-mask results cannot be attributed to the
    intended group, because a different transformation implementation could change
    the full control model before any group perturbation.
    """
    rebuilt = fixed_mask_model(fp32, spec, masks, device, act_quant)
    expected = dict(project_model.named_parameters())
    actual = dict(rebuilt.named_parameters())
    if set(expected) != set(actual):
        raise RuntimeError('Full-mask reconstruction changed parameter names')
    for name in expected:
        if not torch.equal(expected[name].detach().cpu(), actual[name].detach().cpu()):
            raise RuntimeError(f'Full-mask reconstruction differs from team pipeline at {name}')
    del rebuilt


def run_ablations(fp32, spec, masks, loader, device, case, *, scope, act_quant, batch_count):
    sample_loader = limit_loader(loader, batch_count)
    baseline = base_reference(fp32, spec, device, act_quant)
    full = fixed_mask_model(fp32, spec, masks, device, act_quant)
    bmetrics = summary_metrics(evaluate_model(baseline, sample_loader, device, progress=False))
    fmetrics = summary_metrics(evaluate_model(full, sample_loader, device, progress=False))
    result = [dict(case=case, group='ALL', treatment='baseline_unpruned', **bmetrics),
              dict(case=case, group='ALL', treatment='full_pruning', **fmetrics)]
    del baseline, full
    for group, names in sorted(select_groups(masks,fp32,scope).items()):
        for treatment in ('group_only','restore_group'):
            use_masks = masked_variant(masks, names, treatment)
            candidate = fixed_mask_model(fp32, spec, use_masks, device, act_quant)
            m = summary_metrics(evaluate_model(candidate, sample_loader, device, progress=False))
            result.append({'case':case, 'group':group, 'treatment':treatment, **m,
                           'ca_delta_vs_full_pp':m['ca_pct']-fmetrics['ca_pct'],
                           'asr_delta_vs_full_pp':m['asr_non_target_pct']-fmetrics['asr_non_target_pct'],
                           'ca_delta_vs_unpruned_pp':m['ca_pct']-bmetrics['ca_pct'],
                           'asr_delta_vs_unpruned_pp':m['asr_non_target_pct']-bmetrics['asr_non_target_pct']})
            del candidate
    return result


def mask_overlap(a: dict[str,torch.Tensor], b: dict[str,torch.Tensor], label_a, label_b):
    keys = sorted(set(a) & set(b))
    intersection = union = changed = total = 0
    for name in keys:
        aa=(~a[name].cpu().bool()).flatten()
        bb=(~b[name].cpu().bool()).flatten()
        intersection += int((aa & bb).sum())
        union += int((aa | bb).sum())
        changed += int((aa ^ bb).sum())
        total += aa.numel()
    return {'case_a':label_a,'case_b':label_b,'shared_weights':total,
            'mask_removed_jaccard':intersection/union if union else 1.0,
            'mask_disagreement_pct':100*changed/total if total else None,
            'removed_intersection':intersection,'removed_union':union}


def check_existing_result(case, spec, masks, root: Path | None):
    if root is None: return None
    folder = root / run_id(spec)
    path = folder/'masks.pt'
    result = {'case':case,'existing_folder':str(folder),'found':path.is_file()}
    if path.exists():
        recorded=load_masks(path)
        counts=[]
        for name in sorted(set(recorded)|set(masks)):
            if name in recorded and name in masks:
                if recorded[name].shape == masks[name].shape:
                    counts.append(int((recorded[name].cpu().bool()!=masks[name].cpu().bool()).sum()))
                else: counts.append(-1)
            else: counts.append(-1)
        result['masks_identical'] = all(v==0 for v in counts)
        result['mask_disagreement_count'] = sum(v for v in counts if v>0)
        result['different_or_missing_keys'] = sum(v==-1 for v in counts)
    r=folder/'results.json'
    if r.exists():
        payload=json.loads(r.read_text(encoding='utf-8'))
        result['existing_ca_pct']=100*payload['clean_accuracy']
        result['existing_asr_non_target_pct']=100*payload['asr_non_target']
        result['existing_checkpoint_sha256']=payload.get('checkpoint_sha256')
        result['existing_processing_order']=payload.get('processing_order')
    return result


def safe_git_sha():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,stderr=subprocess.DEVNULL,text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):
        return None


def test_no_checkpoint():
    # Fast non-scientific smoke checks of analysis helpers. No CIFAR or QCB checkpoint.
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1=nn.Conv2d(3,4,3)
            self.linear=nn.Linear(4,10)
        def forward(self, x): return self.linear(self.conv1(x).mean((2,3)))
    torch.manual_seed(3)
    model=Toy()
    spec=RunSpec('mobilenetv2',ProcessingOrder.PRUNED,method='global_magnitude',ratio=0.5,seed=0)
    pruned, masks, info=prune_model(model,'global_magnitude',0.5)
    r=mask_statistics(model,spec,masks)
    assert len(r)==2 and sum(x['mask_removed_count'] for x in r)==info['pruned_weight_count']
    assert all(((~mask)&(dict(pruned.named_parameters())[name]!=0)).sum()==0 for name,mask in masks.items())
    assert sum(x['new_nonzero_removed_count'] for x in r) <= sum(x['mask_removed_count'] for x in r)
    print('SELF-TEST PASSED (toy model only; NOT a QCB result)')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/analysis/mobilenetv2')
    p.add_argument('--checkpoint',type=Path,default=None,help='Use manifest-verified checkpoint unless overridden')
    p.add_argument('--data-dir',type=Path,default=ROOT/'datasets/cifar10')
    p.add_argument('--download-data',action='store_true')
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--cases',nargs='+',default=DEFAULT_CASES)
    p.add_argument('--all-matrix',action='store_true',help='Analyze all 40 pruning combinations')
    p.add_argument('--eval',action='store_true',help='Run canonical project CA/ASR evaluation on dataset')
    p.add_argument('--max-batches',type=int,default=0,help='0 for full 10k, >0 for quick pilot (not final evidence)')
    p.add_argument('--diagnostic-batches',type=int,default=4)
    p.add_argument('--activations',action='store_true',help='Compare stage activations to unpruned precision-matched baseline')
    p.add_argument('--activation-batches',type=int,default=2)
    p.add_argument('--ablate',action='store_true',help='Run group_only / restore_group causal probes')
    p.add_argument('--ablation-cases',nargs='+',default=DEFAULT_ABLATION_CASES)
    p.add_argument('--ablation-scope',choices=['kinds','blocks','both'],default='kinds')
    p.add_argument('--ablation-batches',type=int,default=4,help='0 for full dataset; same samples across probes')
    p.add_argument('--existing-runs-root',type=Path,default=None)
    p.add_argument('--save-generated-masks',action='store_true')
    p.add_argument('--no-activation-quantization',action='store_true',help='Ablation; does NOT match team baseline')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        test_no_checkpoint()
        return
    if args.batch_size<=0 or args.max_batches<0 or args.diagnostic_batches<0 or args.activation_batches<1 or args.ablation_batches<0:
        p.error('Invalid batch count')
    if args.ablate and not args.eval:
        p.error('--ablate requires --eval')
    if args.activations and not args.eval:
        p.error('--activations requires --eval')
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0' if args.device=='auto' and torch.cuda.is_available() else
                        'cpu' if args.device=='auto' else args.device)
    checkpoint=args.checkpoint or (ROOT/read_manifest('mobilenetv2')['local_path'])
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing checkpoint: {checkpoint}; run uv run --locked python src/prepare_checkpoints.py --model mobilenetv2')
    fp32=load_checkpoint('mobilenetv2',checkpoint)
    manifest=read_manifest('mobilenetv2')
    mdata=model_metadata(fp32)
    print(f'Loaded SHA-verified checkpoint: {checkpoint} ({len(mdata)} prunable tensors)')
    if args.all_matrix:
        names=[]
        for method in ('global','layerwise'):
            for pct in (30,50,70,90):
                for label in ('P','QP8','PQ8','QP4','PQ4'):
                    names.append(f'{label}-{method}-{pct}')
    else: names=args.cases
    cases=list(dict.fromkeys(map(norm_case_name,names)))
    act_quant=not args.no_activation_quantization
    loader=None
    if args.eval:
        loader=test_loader(str(args.data_dir), download=args.download_data,
                           batch_size=args.batch_size, workers=0, normalize=True, target=0)
        if args.max_batches:
            loader=limit_loader(loader,args.max_batches)
            print('WARNING: max_batches>0 → pilot metrics, not full CIFAR-10 evidence')
    layer_rows=[];case_rows=[];prediction_rows=[];drift_rows=[];ablation_rows=[];existing_rows=[]
    known_masks={}
    if args.eval:
        for name in BASELINE_NAMES:
            spec=case_to_spec(name,args.seed)
            m, _=transformed_model(fp32,spec,device,act_quant)
            metrics=evaluate_model(m,loader,device,progress=False)
            case_rows.append({'case':name,'run_id':run_id(spec),'order':str(spec.order),'bits':spec.bits,
                              'method':None,'ratio':None,**summary_metrics(metrics)})
            diag=predict_diagnostics(m,loader,device,args.diagnostic_batches)
            prediction_rows.append({'case':name,**diag})
            del m
    for index,case in enumerate(cases,1):
        spec=case_to_spec(case,args.seed)
        if spec.method is None:
            raise ValueError(f'Use --cases for pruning cases only; baselines run automatically: {case}')
        print(f'[{index}/{len(cases)}] {case} | order={spec.order} bits={spec.bits} method={spec.method} ratio={spec.ratio}')
        m, tr=transformed_model(fp32,spec,device,act_quant)
        masks={k:v.detach().to('cpu',dtype=torch.bool).clone() for k,v in tr.masks.items()}
        known_masks[case]=masks
        stats=mask_statistics(fp32,spec,masks)
        for r in stats:r['case']=case
        layer_rows.extend(stats)
        selected_old=sum(r['selected_existing_zero_count'] for r in stats)
        selected_new=sum(r['new_nonzero_removed_count'] for r in stats)
        if args.eval:
            metrics=evaluate_model(m,loader,device,progress=False)
            case_rows.append({'case':case,'run_id':run_id(spec),'order':str(spec.order),
                              'bits':spec.bits,'method':spec.method,'ratio':spec.ratio,
                              'mask_selected_existing_zeros':selected_old,
                              'mask_selected_new_nonzero':selected_new,**summary_metrics(metrics)})
            prediction_rows.append({'case':case,**predict_diagnostics(m,loader,device,args.diagnostic_batches)})
            if args.activations:
                ref=base_reference(fp32,spec,device,act_quant)
                drift_rows.extend(activation_drift(ref,m,loader,device,case,args.activation_batches))
                del ref
            if args.ablate and case in args.ablation_cases:
                assert_fixed_mask_reconstruction(fp32, spec, masks, m, device, act_quant)
                print(f'  [PASS] full fixed-mask weights == team pipeline: {case}')
                ablation_rows.extend(run_ablations(fp32,spec,masks,loader,device,case,
                         scope=args.ablation_scope,act_quant=act_quant,batch_count=args.ablation_batches))
        row=check_existing_result(case,spec,masks,args.existing_runs_root)
        if row: existing_rows.append(row)
        if args.save_generated_masks:
            save_masks(args.output/'generated_masks'/f'{case}.pt', masks)
        del m, tr
    for field,file in ((layer_rows,'layer_masks.csv'),
                       (aggregate_mask_rows(layer_rows,'kind'),'kind_masks.csv'),
                       (aggregate_mask_rows(layer_rows,'block'),'block_masks.csv'),
                       (case_rows,'case_metrics.csv'),(prediction_rows,'prediction_diagnostics.csv'),
                       (drift_rows,'activation_drift.csv'),(ablation_rows,'ablations.csv'),
                       (existing_rows,'existing_run_comparison.csv')):
        write_csv(args.output/file,field)
    overlaps=[]
    for a in cases:
        for b in cases:
            if a>=b: continue
            a_spec,b_spec=case_to_spec(a,args.seed),case_to_spec(b,args.seed)
            if a_spec.ratio==b_spec.ratio and (a_spec.method==b_spec.method or a_spec.bits==b_spec.bits):
                overlaps.append(mask_overlap(known_masks[a], known_masks[b], a,b))
    write_csv(args.output/'mask_overlaps.csv',overlaps)
    provenance={
        'repository':'zobbo0408/QuantPrune-X','git_head':safe_git_sha(),
        'audited_reference_commit':'41f85799211ccc9d243f8930dacce7e86afa8d01',
        'checkpoint_path':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
        'manifest_sha256':manifest['sha256'],
        'data_dir':str(args.data_dir),'dataset':'CIFAR-10 test; target=0',
        'ratios':'zeroed individual Conv2d/Linear weights; not channel/structured removal',
        'device':str(device),'torch_version':torch.__version__,
        'full_or_pilot':'pilot' if args.max_batches else 'full',
        'max_batches':args.max_batches,'activation_quantization':act_quant,
        'cases':cases,'seed':args.seed,'eval':args.eval,'ablate':args.ablate,
        'diagnostic_batches':args.diagnostic_batches,'activation_batches':args.activation_batches,
        'ablation_batches':args.ablation_batches,
        'note':'Mask counts do not necessarily equal new nonzero removals. Mask and activation hypotheses need ablations.'
    }
    write_json(args.output/'run_provenance.json',provenance)
    print('Done. Keep original artifacts/runs unchanged; this script writes to',args.output)


if __name__=='__main__':
    main()
