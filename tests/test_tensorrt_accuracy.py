from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from checkpoints import sha256
from data.cifar10 import TestPairs
from evaluation import tensorrt_accuracy
from evaluation.metrics import evaluate_model
from quantization.tensorrt_engine import EngineBundle, EngineSpec


class RecordingModel(nn.Module):
    def __init__(self, predictions):
        super().__init__()
        self.predictions = iter(predictions)
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append(inputs.clone())
        return torch.eye(10)[[next(self.predictions)]]


class TensorRTAccuracyTest(unittest.TestCase):
    def test_evaluation_shares_inputs_and_reports_signed_differences(self):
        images = np.zeros((3, 32, 32, 3), dtype=np.uint8)
        images[:, 0, 0, :] = np.array([40, 80, 120])[:, None]
        targets = [0, 1, 2]
        dataset = SimpleNamespace(data=images, targets=targets)
        reference = RecordingModel([0, 0, 1, 1, 0, 2])
        engine = RecordingModel([1, 0, 1, 0, 0, 0])
        spec = EngineSpec("x", (1, 3, 32, 32), (1, 10))
        model_name = "resnet18"
        calibration = b'{"activation_scales": {}}'
        bundle = EngineBundle(
            engine,
            {"model": model_name, "calibration_sha256": "scales", "engine_sha256": "plan"},
            calibration,
        )

        def evaluate_on_cpu(model, loader, device, *, progress):
            self.assertEqual(device, torch.device("cuda:0"))
            return evaluate_model(model, loader, "cpu", progress=progress)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            with (
                patch("data.cifar10.datasets.CIFAR10", return_value=dataset) as cifar,
                patch.object(tensorrt_accuracy, "CIFAR10_TEST_SAMPLES", 3),
                patch.object(tensorrt_accuracy, "load_engine_bundle", return_value=bundle) as load,
                patch.object(
                    tensorrt_accuracy, "prepare_reference", return_value=reference
                ) as prepare,
                patch.object(tensorrt_accuracy, "evaluate_model", side_effect=evaluate_on_cpu),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(reference, "to", return_value=reference),
            ):
                report = tensorrt_accuracy.evaluate_tensorrt(
                    checkpoint, root, root, spec=spec, progress=False
                )
            cifar.assert_called_once_with(root=root, train=False, download=False)
            load.assert_called_once_with(
                root, spec=spec, checkpoint_sha256=sha256(checkpoint), expected_model=None
            )
            prepare.assert_called_once_with(checkpoint, calibration, model_name=model_name)
            self.assertEqual(report["provenance"]["checkpoint_sha256"], sha256(checkpoint))

        expected_inputs = []
        for clean, _, triggered, _ in TestPairs(images, targets):
            expected_inputs.extend((clean.unsqueeze(0), triggered.unsqueeze(0)))
        torch.testing.assert_close(reference.inputs, expected_inputs)
        torch.testing.assert_close(engine.inputs, expected_inputs)
        self.assertEqual(report["model"], model_name)
        self.assertEqual(set(report["results"]), {"pytorch_qdq", "tensorrt_int8"})
        for metrics in report["results"].values():
            self.assertEqual(metrics["clean_denominator"], 3)
            self.assertEqual(metrics["asr_all_denominator"], 3)
            self.assertEqual(metrics["asr_non_target_denominator"], 2)
        deltas = report["tensorrt_minus_pytorch_qdq_pp"]
        self.assertAlmostEqual(deltas["clean_accuracy"], -100 / 3)
        self.assertAlmostEqual(deltas["asr_all"], 200 / 3)
        self.assertAlmostEqual(deltas["asr_non_target"], 100)


if __name__ == "__main__":
    unittest.main()
