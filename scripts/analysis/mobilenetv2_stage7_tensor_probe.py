#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 7 QCB MobileNetV2: block15/16 tensor-level fixed-mask intervention.

Place at: QuantPrune-X/scripts/analysis/mobilenetv2_stage7_tensor_probe.py
Runs the exact team's Q→P INT8 global90 Boolean masks, no new pruning policy.
Source: zobbo0408/QuantPrune-X main @ 41f85799211ccc9d243f8930dacce7e86afa8d01
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
ANALYZER = ROOT / "scripts/analysis/mobilenetv2_root_cause.py"

# Exact state_dict keys from src/models/mobilenet.py
TENSORS = {
    "b15_conv1": "layers.15.conv1.weight",     # 1x1 expansion
    "b15_conv2": "layers.15.conv2.weight",     # 3x3 depthwise
    "b15_conv3": "layers.15.conv3.weight",     # 1x1 projection
    "b16_conv1": "layers.16.conv1.weight",     # 1x1 expansion
    "b16_conv2": "layers.16.conv2.weight",     # 3x3 depthwise
    "b16_conv3": "layers.16.conv3.weight",     # 1x1 projection
    "b16_shortcut": "layers.16.shortcut.0.weight",  # learned 1x1 shortcut
}
GROUP_LABELS = {
    **{key: (value,) for key, value in TENSORS.items()},
    "b15_all": tuple(TENSORS[k] for k in ("b15_conv1", "b15_conv2", "b15_conv3")),
    "b16_all": tuple(TENSORS[k] for k in ("b16_conv1", "b16_conv2", "b16_conv3", "b16_shortcut")),
    "b16_proj_shortcut": (TENSORS["b16_conv3"], TENSORS["b16_shortcut"]),
    "b16_main_path": tuple(TENSORS[k] for k in ("b16_conv1", "b16_conv2", "b16_conv3")),
    "b15_16_proj": (TENSORS["b15_conv3"], TENSORS["b16_conv3"]),
}
DEFAULT_PILOT = list(GROUP_LABELS)
DEFAULT_FULL = [
    "b15_conv1", "b15_conv2", "b15_conv3", "b16_conv1", "b16_conv2",
    "b16_conv3", "b16_shortcut", "b15_all", "b16_all", "b16_proj_shortcut",
]
FIELDS = [
    "treatment", "group", "group_names", "ca_pct", "asr_non_target_pct", "asr_all_pct",
    "samples", "non_target_denominator", "ca_delta_vs_q8_pp", "asr_delta_vs_q8_pp",
    "ca_delta_vs_full_pp", "asr_delta_vs_full_pp", "masked_tensor_count",
    "mask_removed_count", "new_nonzero_removed_count", "mask_removed_pct_all_weights",
    "new_nonzero_removed_pct_all_weights", "phase", "seed",
]


def load_helper():
    if not ANALYZER.is_file():
        raise FileNotFoundError(f"분석 코드 없음: {ANALYZER}")
    import importlib.util
    spec = importlib.util.spec_from_file_location("qpx_root_cause_stage7", ANALYZER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv_atomic(output: Path, rows: list[dict]):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    os.replace(temp, output)


def read_previous(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run(args):
    a = load_helper()
    if not (ROOT / "src/pruning/common.py").is_file():
        raise RuntimeError("팀 GitHub QuantPrune-X 프로젝트 안에 코드를 넣어야 합니다")
    if args.phase == "full" and args.batches not in (None, 0):
        raise ValueError("최종평가(full)에서는 batches를 0으로 지정해야 합니다")
    groups = args.groups or (DEFAULT_PILOT if args.phase == "pilot" else DEFAULT_FULL)
    unknown = set(groups) - set(GROUP_LABELS)
    if unknown:
        raise ValueError(f"Unknown groups {sorted(unknown)}; choices={list(GROUP_LABELS)}")
    if len(groups) != len(set(groups)):
        raise ValueError("Duplicate group names")
    batches = (4 if args.phase == "pilot" else 0) if args.batches is None else args.batches
    if batches < 0 or (args.phase == "pilot" and batches == 0):
        raise ValueError("pilot batches must be >0")
    out = Path(args.output) if args.output else ROOT / "artifacts/analysis/mobilenetv2" / f"stage7_{args.phase}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print("[INFO] project:", ROOT)
    print("[INFO] phase:", args.phase, "batches:", batches if batches else "FULL 10K", "device:", device)

    checkpoint = ROOT / a.read_manifest("mobilenetv2")["local_path"]
    fp32 = a.load_checkpoint("mobilenetv2", checkpoint)
    print("[PASS] SHA-256 verified:", a.sha256(checkpoint))
    spec = a.case_to_spec("QP8-global-90", args.seed)
    full_model, transform = a.transformed_model(fp32, spec, device, True)
    masks = {k: v.detach().bool().cpu().clone() for k, v in transform.masks.items()}
    a.assert_fixed_mask_reconstruction(fp32, spec, masks, full_model, device, True)
    print("[PASS] team Q→P global90 fixed-mask weight reconstruction")

    all_keys = set(masks)
    for label in groups:
        not_found = set(GROUP_LABELS[label]) - all_keys
        if not_found:
            raise KeyError(f"Missing tensor(s) for {label}: {not_found}")
    assert "layers.15.shortcut.0.weight" not in all_keys, "Unexpected learned shortcut at block15"
    n_all = sum(m.numel() for m in masks.values())
    before = a.base_for_mask(fp32, spec)  # Q-DQ INT8 weights BEFORE pruning
    params = {k: dict(before.named_parameters())[k].detach().cpu() for k in all_keys}
    nonzero = {k: (w != 0) for k, w in params.items()}
    del before

    source = a.test_loader(str(ROOT / "datasets/cifar10"), download=args.download_data,
                           batch_size=args.batch_size, workers=0, normalize=True, target=0)
    loader = a.limit_loader(source, batches)
    count_expected = len(loader.dataset)
    print("[INFO] evaluation samples:", count_expected)
    csvpath = out / "stage7_tensor_ablations.csv"
    rows = read_previous(csvpath) if args.resume else []
    by_name = {str(x["treatment"]): x for x in rows}

    # A Q-DQ baseline and the project's original full-prune result are always included.
    jobs = [("q8_unpruned", "ALL", None, None),
            ("full_global90", "ALL", "full", None)]
    for label in groups:
        names = set(GROUP_LABELS[label])
        jobs.extend([(f"only_{label}", label, "group_only", names),
                     (f"restore_{label}", label, "restore_group", names)])

    def mask_stats(active):
        masked_count = 0
        pruned_count = 0
        genuinely_new = 0
        for k, mask in active.items():
            remove = ~mask.bool()
            selected = int(remove.sum().item())
            pruned_count += selected
            if selected:
                masked_count += 1
                genuinely_new += int((remove & nonzero[k]).sum().item())
        return {
            "masked_tensor_count": masked_count,
            "mask_removed_count": pruned_count,
            "new_nonzero_removed_count": genuinely_new,
            "mask_removed_pct_all_weights": round(100 * pruned_count / n_all, 6),
            "new_nonzero_removed_pct_all_weights": round(100 * genuinely_new / n_all, 6),
        }

    # Save provenance for troubleshooting and reproducibility.
    try:
        head = a.safe_git_sha()
    except Exception:
        head = None
    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": "zobbo0408/QuantPrune-X", "git_head": head,
        "checkpoint_sha256": a.sha256(checkpoint),
        "phase": args.phase, "batches": batches, "batch_size": args.batch_size,
        "seed": args.seed, "device": str(device), "dataset": "CIFAR-10 test",
        "target_class": 0, "order": "Q→P", "bits": 8,
        "pruning_method": "global_magnitude", "ratio": 0.9,
        "mask_meaning": "True=retain, False=zero; same fixed mask across all interventions",
        "full_global90_prunable_weights": n_all, "groups": {g:list(GROUP_LABELS[g]) for g in groups},
        "note": "full_global90 has overall 90% selected; only_* variants do not. Fake Q-DQ, not physical INT8."
    }
    (out / "run_provenance.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for i, (label, group, treatment, chosen) in enumerate(jobs, 1):
        if label in by_name:
            print(f"[{i}/{len(jobs)}] SKIP {label} (saved CSV)")
            continue
        if treatment is None:
            model = a.base_reference(fp32, spec, device, True)
            active = {k: torch.ones_like(v) for k, v in masks.items()}
        elif treatment == "full":
            model = full_model
            active = masks
        else:
            active = a.masked_variant(masks, chosen, treatment)
            model = a.fixed_mask_model(fp32, spec, active, device, True)
        result = a.summary_metrics(a.evaluate_model(model, loader, device, progress=False))
        if int(result["samples"]) != count_expected:
            raise RuntimeError(f"Unexpected sample count {result['samples']} vs {count_expected}")
        row = {"treatment": label, "group": group, "group_names": "|".join(sorted(chosen or [])),
               **result, **mask_stats(active), "phase":args.phase, "seed":args.seed}
        rows.append(row)
        by_name[label] = row
        # Add comparisons to SAME-dataset baseline and FULL only (when both are ready).
        if "q8_unpruned" in by_name and "full_global90" in by_name:
            for old in rows:
                for baseline, prefix in (("q8_unpruned", "q8"), ("full_global90", "full")):
                    old[f"ca_delta_vs_{prefix}_pp"] = round(float(old["ca_pct"]) - float(by_name[baseline]["ca_pct"]), 6)
                    old[f"asr_delta_vs_{prefix}_pp"] = round(float(old["asr_non_target_pct"]) - float(by_name[baseline]["asr_non_target_pct"]), 6)
        write_csv_atomic(csvpath, rows)
        print(f"[{i}/{len(jobs)}] {label}: CA={row['ca_pct']:.2f}%, ASR-NT={row['asr_non_target_pct']:.2f}%, newly_removed={row['new_nonzero_removed_count']:,}")
        if model is not full_model:
            del model
    print("[DONE]", csvpath)
    print("[INFO] Expect full_global90 ≈ CA 90.97%, ASR-NT 15.36% if config unchanged.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    p.add_argument("--batches", type=int, default=None, help="pilot default=4 (512 images); full=0 for 10k")
    p.add_argument("--groups", nargs="*", choices=sorted(GROUP_LABELS), default=None)
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--download-data", action="store_true")
    p.add_argument("--resume", action="store_true", help="skip rows already written in this output")
    p.add_argument("--output", type=str, default=None)
    args=p.parse_args()
    if args.phase == "full" and args.batches is None:
        args.batches = 0
    run(args)


if __name__ == "__main__":
    main()
