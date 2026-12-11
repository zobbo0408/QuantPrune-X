"""Unit tests for the pure helpers of analysis/resnet18/tensor_ablation.py."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[1] / "analysis/resnet18/tensor_groups.py"
_SPEC = importlib.util.spec_from_file_location("tensor_groups", _PATH)
tensor_groups = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tensor_groups)

NAMES = [
    "conv1", "layer2.0.conv1", "layer2.0.conv2", "layer2.0.shortcut.0",
    "layer2.1.conv1", "layer2.1.conv2", "layer3.0.conv1", "fc",
]


class StageGroupsTest(unittest.TestCase):
    def test_singles_cover_every_stage_tensor(self):
        groups = tensor_groups.stage_groups("layer2", NAMES)
        singles = [tensors for name, tensors in groups.items() if len(tensors) == 1]
        self.assertEqual(sorted(t for (t,) in singles), sorted(n for n in NAMES if n.startswith("layer2.")))

    def test_combinations(self):
        groups = tensor_groups.stage_groups("layer2", NAMES)
        self.assertEqual(groups["layer2.0.main"], ("layer2.0.conv1", "layer2.0.conv2"))
        self.assertEqual(groups["layer2.0.conv2+shortcut"], ("layer2.0.conv2", "layer2.0.shortcut.0"))
        self.assertEqual(groups["layer2.main_all"],
                         ("layer2.0.conv1", "layer2.0.conv2", "layer2.1.conv1", "layer2.1.conv2"))
        self.assertEqual(len(groups["layer2.all"]), 5)

    def test_unknown_stage_rejected(self):
        with self.assertRaises(ValueError):
            tensor_groups.stage_groups("layer9", NAMES)


class RestrictTest(unittest.TestCase):
    def setUp(self):
        self.masks = {f"{name}.weight": torch.ones(2, dtype=torch.bool) for name in NAMES}

    def test_only_keeps_group(self):
        kept = tensor_groups.restrict(self.masks, ("layer2.0.conv1",), "only")
        self.assertEqual(list(kept), ["layer2.0.conv1.weight"])

    def test_restore_drops_group(self):
        kept = tensor_groups.restrict(self.masks, ("layer2.0.conv1",), "restore")
        self.assertNotIn("layer2.0.conv1.weight", kept)
        self.assertEqual(len(kept), len(NAMES) - 1)

    def test_does_not_mutate_input(self):
        tensor_groups.restrict(self.masks, ("fc",), "only")
        self.assertEqual(len(self.masks), len(NAMES))

    def test_prefix_is_not_a_match(self):
        masks = {"layer2.0.conv1.weight": torch.ones(1, dtype=torch.bool),
                 "layer2.0.conv10.weight": torch.ones(1, dtype=torch.bool)}
        self.assertEqual(list(tensor_groups.restrict(masks, ("layer2.0.conv1",), "only")), ["layer2.0.conv1.weight"])

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            tensor_groups.restrict(self.masks, ("fc",), "keep")


class MaskStatsTest(unittest.TestCase):
    def test_counts_against_reference(self):
        reference = {"a.weight": torch.tensor([0.0, 1.0, 2.0, 3.0])}
        final = {"a.weight": torch.tensor([0.0, 0.0, 2.0, 0.0])}
        masks = {"a.weight": torch.tensor([False, False, True, False])}
        stats = tensor_groups.mask_stats(masks, reference, final)
        self.assertEqual(stats["mask_removed_count"], 3)
        self.assertEqual(stats["selected_existing_zero_count"], 1)
        self.assertEqual(stats["new_zero_vs_reference"], 2)
        self.assertAlmostEqual(stats["removed_l2_energy_pct"], 100 * 10 / 14)


if __name__ == "__main__":
    unittest.main()
