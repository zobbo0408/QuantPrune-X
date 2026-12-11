"""Contract tests for VGG16 fixed-mask analysis helpers."""
import unittest

import torch

from analysis.vgg16.common import (
    VGG16_COMBINATIONS,
    VGG16_GROUPS,
    group_parameter_names,
    select_masks,
)
from models.registry import create_model


class VGG16AnalysisTest(unittest.TestCase):
    def test_all_vgg16_weight_layers_are_named(self):
        self.assertEqual(len(VGG16_GROUPS), 16)

    def test_group_parameters_exist(self):
        parameters = dict(create_model("vgg16").named_parameters())
        for names in VGG16_GROUPS.values():
            for name in names:
                self.assertIn(name, parameters)
                self.assertGreaterEqual(parameters[name].ndim, 2)

    def test_combinations_expand_to_known_parameters(self):
        known = {name for names in VGG16_GROUPS.values() for name in names}
        for combination in VGG16_COMBINATIONS:
            self.assertTrue(set(group_parameter_names(combination)).issubset(known))

    def test_only_and_restore_are_complements_of_intervention_scope(self):
        full = {
            "a": torch.tensor([True, False]),
            "b": torch.tensor([False, True]),
        }
        only = select_masks(full, ["a"], mode="only")
        restore = select_masks(full, ["a"], mode="restore")
        self.assertTrue(torch.equal(only["a"], full["a"]))
        self.assertTrue(only["b"].all())
        self.assertTrue(restore["a"].all())
        self.assertTrue(torch.equal(restore["b"], full["b"]))

    def test_unknown_group_is_rejected(self):
        with self.assertRaises(ValueError):
            group_parameter_names("not-a-layer")


if __name__ == "__main__":
    unittest.main()
