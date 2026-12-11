import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from checkpoints import sha256
from data.cifar10 import TestPairs
from evaluation import tensorrt_benchmark
from quantization.tensorrt_engine import EngineBundle, EngineSpec


class RecordingModel(torch.nn.Identity):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append(inputs.clone())
        return inputs


class TensorRTBenchmarkTest(unittest.TestCase):
    def test_benchmark_runs_both_models_in_clean_then_triggered_order(self):
        images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        images[:, 0, 0, :] = np.array([40, 80])[:, None]
        targets = [0, 1]
        dataset = SimpleNamespace(data=images, targets=targets)
        engine = RecordingModel()
        reference = RecordingModel()
        spec = EngineSpec("x", (1, 3, 32, 32), (1, 10))
        bundle = EngineBundle(
            engine, {"model": "vgg16", "calibration_sha256": "scales", "engine_sha256": "plan"}, b"{}"
        )
        event = Mock()
        event.elapsed_time.return_value = 1.0
        measure_model = tensorrt_benchmark._measure_model

        def measure_on_cpu(model, inputs, _device, *, free_before):
            return measure_model(model, inputs, torch.device("cpu"), free_before=free_before)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"weights")
            with (
                patch("data.cifar10.datasets.CIFAR10", return_value=dataset),
                patch.object(tensorrt_benchmark, "CIFAR10_TEST_PAIRS", 2),
                patch.object(tensorrt_benchmark, "WARMUP_REQUESTS", 0),
                patch.object(tensorrt_benchmark, "load_engine_bundle", return_value=bundle),
                patch.object(tensorrt_benchmark, "prepare_reference", return_value=reference),
                patch.object(tensorrt_benchmark, "_measure_model", side_effect=measure_on_cpu),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(torch.cuda, "synchronize"),
                patch.object(torch.cuda, "mem_get_info", return_value=(123, 456)),
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "Event", return_value=event),
            ):
                tensorrt_benchmark.benchmark_tensorrt(checkpoint, root, root, spec=spec)

        expected_inputs = []
        for clean, _, triggered, _ in TestPairs(images, targets):
            expected_inputs.extend((clean.unsqueeze(0), triggered.unsqueeze(0)))

        # Each model runs the first request, the transfer loop, then the GPU forward loop.
        expected_calls = [expected_inputs[0], *expected_inputs, *expected_inputs]
        torch.testing.assert_close(engine.inputs, expected_calls)
        torch.testing.assert_close(reference.inputs, expected_calls)

    def test_benchmark_reports_latency_changes_and_matching_accuracy(self):
        pytorch = {
            "latency_ms": {
                "gpu_forward": {"p50": 2.0, "p95": 4.0},
                "with_transfers": {"p50": 4.0, "p95": 8.0},
            },
        }
        tensorrt = {
            "latency_ms": {
                "gpu_forward": {"p50": 1.0, "p95": 3.0},
                "with_transfers": {"p50": 5.0, "p95": 12.0},
            },
        }
        accuracy_results = {
            "pytorch_qdq": {"clean_accuracy": 0.75, "asr_all": 0.50, "asr_non_target": 0.25},
            "tensorrt_int8": {"clean_accuracy": 0.50, "asr_all": 0.25, "asr_non_target": 0.50},
        }
        spec = EngineSpec("x", (1, 3, 32, 32), (1, 10))
        model_name = "mobilenetv2"

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"weights")
            provenance = {
                "checkpoint_sha256": sha256(checkpoint),
                "calibration_sha256": "scales",
                "engine_sha256": "plan",
            }
            accuracy = root / "accuracy.json"
            accuracy.write_text(json.dumps({
                "provenance": provenance,
                "results": accuracy_results,
            }))
            bundle = EngineBundle(torch.nn.Identity(), {"model": model_name, **provenance}, b"{}")
            reference = torch.nn.Identity()
            inputs = [torch.zeros(spec.input_shape)]
            with (
                patch.object(
                    tensorrt_benchmark, "_load_inputs", return_value=inputs
                ) as load_inputs,
                patch.object(tensorrt_benchmark, "load_engine_bundle", return_value=bundle) as load,
                patch.object(
                    tensorrt_benchmark, "prepare_reference", return_value=reference
                ) as prepare,
                patch.object(tensorrt_benchmark, "_free_memory_bytes", return_value=123),
                patch.object(tensorrt_benchmark, "_measure_model", side_effect=[tensorrt, pytorch]),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "empty_cache"),
            ):
                report = tensorrt_benchmark.benchmark_tensorrt(
                    checkpoint, root, root, spec=spec, accuracy_report=accuracy
                )
            load_inputs.assert_called_once_with(root, batch_size=spec.input_shape[0])
            load.assert_called_once_with(
                root, spec=spec, checkpoint_sha256=provenance["checkpoint_sha256"], expected_model=None
            )
            prepare.assert_called_once_with(
                checkpoint, bundle.calibration, model_name=model_name
            )

        self.assertEqual(report["model"], model_name)
        self.assertEqual(report["results"], {"pytorch_qdq": pytorch, "tensorrt_int8": tensorrt})
        self.assertIsNone(report["tensorrt_compile_ms"])
        self.assertEqual(report["tensorrt_vs_pytorch_qdq_latency_change_percent"], {
            "gpu_forward": {"p50": -50, "p95": -25},
            "with_transfers": {"p50": 25, "p95": 50},
        })
        self.assertEqual(report["accuracy"]["results"], accuracy_results)
        self.assertEqual(report["accuracy"]["tensorrt_minus_pytorch_qdq_pp"], {
            "clean_accuracy": -25, "asr_all": -25, "asr_non_target": 25,
        })

    def test_accuracy_report_requires_all_three_matching_hashes(self):
        provenance = {
            "checkpoint_sha256": "weights",
            "calibration_sha256": "scales",
            "engine_sha256": "plan",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "accuracy.json"
            for field in provenance:
                with self.subTest(field=field):
                    path.write_text(json.dumps({"provenance": {**provenance, field: "old"}}))
                    with self.assertRaisesRegex(ValueError, "accuracy report does not match"):
                        tensorrt_benchmark._read_accuracy_report(path, provenance)


if __name__ == "__main__":
    unittest.main()
