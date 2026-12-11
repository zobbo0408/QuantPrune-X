"""ResNet-18 tensor-level only/restore ablation (team plan for the final presentation).

Narrows the stage results ("layer3 switches the backdoor on", "pruning layer2 blocks it")
down to individual tensors and blocks.

  A  activation : global 70% FP32 mask (P), only/restore over layer3 tensors and combinations
  B  defense    : layer-wise r% mask on layer2 only, r ∈ {70, 75, 80}, INT8/INT4, P→Q and Q→P,
                  only/restore over layer2 tensors and combinations
  C  global95   : global 95% mask (P, P→Q8, P→Q4), only/restore per stage and per layer2 group,
                  to explain why global 95% switches the backdoor off again

Every condition is evaluated on the full CIFAR-10 test set (10,000 images, ~6 s each), so no
pilot subset is needed. ``new_zero_vs_reference`` counts weights that are nonzero in the
reference (FP32 for P, same-bit Q-only otherwise) and zero after the intervention.
Results are appended row by row; re-running skips finished rows.
Run: PYTHONPATH=src uv run --locked python analysis/resnet18/tensor_ablation.py
"""
from __future__ import annotations

import copy
import csv
import sys
import time
from pathlib import Path

from torch import nn

from checkpoints import ROOT, load_checkpoint, read_manifest
from data.cifar10 import test_loader
from evaluation.metrics import evaluate_model
from evaluation.runtime import resolve_device, seed_everything
from experiments.transforms import assert_masked_zero
from pruning.common import prune_model
from pruning.masks import apply_masks
from quantization.layers import configure_model
from quantization.materialize_qdq import quantize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tensor_groups import mask_stats, restrict, stage_groups  # noqa: E402

OUTPUT = ROOT / "artifacts/analysis/resnet18/tensor_ablation.csv"
CA_BUDGET_PP = 2.0
DEFENSE_RATIOS = (0.7, 0.75, 0.8)
FIELDS = ("part", "base_mask", "order", "bits", "ratio", "mode", "group", "tensors", "n_tensors",
          "mask_removed_count", "selected_existing_zero_count", "new_zero_vs_reference",
          "removed_l2_energy_pct", "clean_accuracy", "asr_all", "asr_non_target",
          "ca_delta_pp", "passes_ca_budget", "samples")


def stage_of(module_name: str) -> str:
    if module_name.startswith("layer"):
        return module_name.split(".")[0]
    return "stem" if module_name == "conv1" else "fc"


class Runner:
    def __init__(self, model: nn.Module, loader, device):
        self.fp32, self.loader, self.device = model, loader, device
        self.modules = [n for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        self.params = [f"{name}.weight" for name in self.modules]
        self.quantized = {bits: quantize(model, bits)[0] for bits in (8, 4)}
        self.baseline_ca: dict[int | None, float] = {}
        self.done = self._load_done()

    @staticmethod
    def _key(row) -> tuple:
        return tuple(str(row[field]) for field in ("part", "order", "bits", "ratio", "mode", "group"))

    def _load_done(self) -> set[tuple]:
        if not OUTPUT.exists():
            return set()
        with OUTPUT.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["mode"] == "baseline":
                bits = int(row["bits"]) if row["bits"] else None
                self.baseline_ca[bits] = float(row["clean_accuracy"])
        return {self._key(row) for row in rows}

    def build(self, order: str, bits: int | None, masks: dict | None) -> nn.Module:
        if order in ("FP32", "P"):
            model = copy.deepcopy(self.fp32)
        elif order == "P→Q":
            model = quantize(self.fp32, bits, mask=masks)[0]
        else:  # "Q" or "Q→P"
            model = copy.deepcopy(self.quantized[bits])
        if masks:
            apply_masks(model, masks)
            assert_masked_zero(model, masks)
        return model

    def record(self, part, base, order, bits, ratio, mode, group, tensors, masks) -> None:
        row = {"part": part, "order": order, "bits": bits or "", "ratio": ratio, "mode": mode, "group": group}
        if self._key(row) in self.done:
            return
        model = self.build(order, bits, masks)
        reference = self.quantized[bits] if bits else self.fp32
        ref_weights = {p: w for p, w in reference.named_parameters() if p in self.params}
        out_weights = dict(model.named_parameters())
        stats = mask_stats(masks or {}, ref_weights, out_weights)
        if bits:
            configure_model(model, bits, weight=False, activation=True)
        metrics = evaluate_model(model.to(self.device), self.loader, self.device, progress=False)
        ca = 100 * metrics["clean_accuracy"]
        if mode == "baseline":
            self.baseline_ca[bits] = ca
        delta = ca - self.baseline_ca[bits]
        row.update(base_mask=base, tensors=";".join(tensors), n_tensors=len(tensors), **stats,
                   clean_accuracy=round(ca, 4), asr_all=round(100 * metrics["asr_all"], 4),
                   asr_non_target=round(100 * metrics["asr_non_target"], 4), ca_delta_pp=round(delta, 4),
                   passes_ca_budget=delta >= -CA_BUDGET_PP, samples=metrics.get("samples", 10000))
        self._append(row)
        print(f"{part:<10}{order:<5}{bits or '':<3}{ratio:<6}{mode:<9}{group:<26}"
              f"CA={row['clean_accuracy']:6.2f} NT={row['asr_non_target']:6.2f} "
              f"new0={stats['new_zero_vs_reference']:>9,}", flush=True)

    def _append(self, row: dict) -> None:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        new_file = not OUTPUT.exists()
        with OUTPUT.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        self.done.add(self._key(row))

    def ablate(self, part, base, order, bits, ratio, masks, groups: dict[str, tuple[str, ...]]) -> None:
        """Full mask, then only/restore for each group (skipping duplicates of full/baseline)."""
        all_tensors = tuple(sorted({name.rsplit(".", 1)[0] for name in masks}))
        self.record(part, base, order, bits, ratio, "full", "full", all_tensors, masks)
        for group, tensors in groups.items():
            for mode in ("only", "restore"):
                subset = restrict(masks, tensors, mode)
                if not subset or set(subset) == set(masks):
                    continue
                self.record(part, base, order, bits, ratio, mode, group, tensors, subset)

    def masks_for(self, method: str, ratio: float, source: nn.Module, stage: str | None = None) -> dict:
        excluded = [n for n in self.modules if stage and stage_of(n) != stage]
        return prune_model(source, method, ratio, exclude_layers=excluded)[1]


def main() -> None:
    seed_everything(0)
    device = resolve_device("cuda")
    loader = test_loader(str(ROOT / "datasets/cifar10"), batch_size=128, workers=0, normalize=True, target=0)
    model = load_checkpoint("resnet18", ROOT / read_manifest("resnet18")["local_path"])
    run = Runner(model, loader, device)
    started = time.perf_counter()

    for bits, order in ((None, "FP32"), (8, "Q"), (4, "Q")):
        run.record("baseline", "-", order, bits, 0.0, "baseline", "-", (), None)

    # A. which layer3 tensor switches the backdoor on (global 70%, FP32)
    g70 = run.masks_for("global_magnitude", 0.7, model)
    run.ablate("A_layer3", "global70", "P", None, 0.7, g70, stage_groups("layer3", run.modules))

    # B. which layer2 tensor carries the defense (layer-wise r% on layer2 only)
    layer2 = stage_groups("layer2", run.modules)
    for ratio in DEFENSE_RATIOS:
        for bits in (4, 8):
            for order in ("P→Q", "Q→P"):
                source = model if order == "P→Q" else run.quantized[bits]
                masks = run.masks_for("layerwise_magnitude", ratio, source, stage="layer2")
                run.ablate("B_layer2", f"layerwise{int(ratio * 100)}_layer2", order, bits, ratio, masks, layer2)

    # C. why global 95% switches it off again
    stages = {}
    for name in run.modules:
        stages.setdefault(f"stage:{stage_of(name)}", []).append(name)
    layer2_parts = {key: value for key, value in layer2.items() if key != "layer2.all"}  # = stage:layer2
    groups = {key: tuple(value) for key, value in stages.items()} | layer2_parts
    g95 = run.masks_for("global_magnitude", 0.95, model)
    for bits, order in ((None, "P"), (8, "P→Q"), (4, "P→Q")):
        run.ablate("C_global95", "global95", order, bits, 0.95, g95, groups)

    print(f"done in {time.perf_counter() - started:.0f}s → {OUTPUT}")


if __name__ == "__main__":
    main()
