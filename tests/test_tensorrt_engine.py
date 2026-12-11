import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from checkpoints import sha256
from quantization import tensorrt_engine
from quantization.checkpoint_export import Int8Checkpoint
from quantization.tensorrt_engine import EngineSpec, _layer_report
from quantization.tensorrt_model import _checkpoint_model_name

TEST_ENGINE = EngineSpec(input_name="images", input_shape=(1, 3, 4, 4), output_shape=(1, 2))


class TensorRTCheckpointModelTest(unittest.TestCase):
    def test_model_is_read_from_checkpoint_with_fallback_for_older_exports(self):
        checkpoint = Int8Checkpoint({}, {}, {"model": "mobilenetv2"})
        self.assertEqual(_checkpoint_model_name(checkpoint, None), "mobilenetv2")
        legacy = Int8Checkpoint({}, {}, {})
        self.assertEqual(_checkpoint_model_name(legacy, "alexnet"), "alexnet")

    def test_model_must_be_identified_and_match_any_explicit_name(self):
        for metadata, expected, error in (
            ({}, None, "specify --model"),
            ({"model": "../alexnet"}, None, "unsupported checkpoint model"),
            ({"model": "mobilenetv2"}, "vgg16", "expected a CIFAR-10 vgg16 checkpoint"),
        ):
            with self.subTest(metadata=metadata, expected=expected):
                with self.assertRaisesRegex(ValueError, error):
                    _checkpoint_model_name(Int8Checkpoint({}, {}, metadata), expected)


class TensorRTEngineLoadTest(unittest.TestCase):
    def test_load_uses_metadata_model_and_requires_matching_environment(self):
        environment = {"compute_capability": [8, 6]}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            calibration = directory / "calibration.json"
            calibration.write_text("{}")
            engine = directory / "resnet18.engine"
            engine.write_bytes(b"engine")
            metadata = {
                "model": "resnet18",
                "environment": environment,
                "calibration_sha256": sha256(calibration),
                "engine_sha256": sha256(engine),
            }
            metadata_path = directory / "metadata.json"
            metadata_path.write_text(json.dumps(metadata))

            with (
                patch.object(tensorrt_engine, "_require_cuda"),
                patch.object(tensorrt_engine, "_environment", return_value=environment),
                patch.object(tensorrt_engine, "_deserialize") as deserialize,
            ):
                self.assertIs(
                    tensorrt_engine.load_engine(directory, spec=TEST_ENGINE),
                    deserialize.return_value,
                )
                deserialize.assert_called_once_with(b"engine", TEST_ENGINE)
                with self.assertRaisesRegex(ValueError, "engine metadata does not match"):
                    tensorrt_engine.load_engine(directory, spec=TEST_ENGINE, expected_model="vgg16")
                for field, mismatch, error in (
                    ("model", "../resnet18", "unsupported model in engine metadata"),
                    ("environment", {"compute_capability": [7, 5]}, "engine environment changed"),
                ):
                    with self.subTest(field=field):
                        metadata_path.write_text(json.dumps({**metadata, field: mismatch}))
                        with self.assertRaisesRegex(ValueError, error):
                            tensorrt_engine.load_engine(directory, spec=TEST_ENGINE)
                deserialize.assert_called_once()


class TensorRTEngineBuildTest(unittest.TestCase):
    def test_build_rejects_non_int8_and_unverified_layers_without_publishing(self):
        inspection = {"Layers": [{
            "Name": "stem/convolution",
            "ParameterType": "Convolution",
            "Inputs": [{"Format/Datatype": "Float"}],
            "Weights": {"Type": "Float"},
        }]}
        engine = Mock()
        engine.get_layer_info.return_value = json.dumps(inspection)
        compiler = SimpleNamespace(compile_int8_engine=Mock(return_value=b"engine"))
        prepared = "alexnet", torch.nn.Identity(), {"stem": "Conv2d", "head": "Linear"}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "checkpoint.pt"
            checkpoint.write_bytes(b"weights")
            output = directory / "bundle"
            with (
                patch.dict(sys.modules, {"quantization.tensorrt_compile": compiler}),
                patch.object(tensorrt_engine, "ARTIFACT_ROOT", directory),
                patch.object(tensorrt_engine, "_require_cuda"),
                patch.object(tensorrt_engine, "prepare_model_for_engine", return_value=prepared),
                patch.object(tensorrt_engine, "_deserialize", return_value=engine),
                patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
                patch.object(torch.cuda, "synchronize"),
                self.assertRaisesRegex(RuntimeError, r"stem \(FP32\), head \(unknown\)"),
            ):
                tensorrt_engine.build_engine(checkpoint, directory, output, spec=TEST_ENGINE)
            self.assertFalse(output.exists())
            engine.assert_not_called()


class TensorRTEngineReportTest(unittest.TestCase):
    def test_fused_kernels_match_module_names_and_report_int8_operands(self):
        conv = {
            "Name": "[CONVOLUTION]-[aten_ops.convolution.default]-[stem.0/convolution] + ReLU",
            "ParameterType": "Convolution",
            "Inputs": [{"Format/Datatype": "Int8"}],
            "Outputs": [{"Format/Datatype": "Float"}],
            "Weights": {"Type": "Int8"},
        }
        linear = {
            "Name": "[MATRIX_MULTIPLY]_[aten_ops_addmm_default]_[head_1/addmm]",
            "LayerType": "gemm",
            "Inputs": [{"Format/Datatype": "Int8"}],
            "Outputs": [{"Format/Datatype": "Float"}],
            "TacticName": "sm80_xmma_gemm_i8f32_i8i32_f32_tn",
        }
        relu = {"Name": "head_1/relu", "LayerType": "PointWise"}
        layer_kinds = {"stem.0": "Conv2d", "head.1": "Linear"}

        rows = _layer_report(layer_kinds, {"Layers": [conv, relu, linear]})

        self.assertEqual(
            [row["engine_layers"] for row in rows], [[conv["Name"]], [linear["Name"]]]
        )
        self.assertEqual([row["precision"] for row in rows], ["INT8", "INT8"])
        self.assertTrue(all(not row["pytorch_fallback"] for row in rows))

    def test_missing_ambiguous_and_output_only_evidence_is_unknown(self):
        conv = {
            "Name": "stem.10/convolution",
            "ParameterType": "Convolution",
            "Inputs": [{"Format/Datatype": "Float"}],
            "Outputs": [{"Format/Datatype": "Int8"}],
        }
        linear = {"Name": "head.1/addmm", "LayerType": "gemm"}
        layer_kinds = {"stem.1": "Conv2d", "stem.10": "Conv2d", "head.1": "Linear"}

        rows = _layer_report(layer_kinds, {"Layers": [conv, linear, linear]})

        self.assertEqual(rows[0]["engine_layers"], [])
        self.assertEqual([row["precision"] for row in rows], ["unknown"] * 3)


if __name__ == "__main__":
    unittest.main()
