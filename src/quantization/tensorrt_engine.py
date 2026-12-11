"""Build and reload standalone TensorRT engines for calibrated models."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import re
import tempfile
from time import perf_counter

import torch

from checkpoints import ROOT, sha256
from models.registry import MODEL_NAMES

from .tensorrt_model import prepare_model_for_engine

ARTIFACT_ROOT = ROOT / "artifacts/tensorrt"


@dataclass(frozen=True)
class EngineSpec:
    input_name: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]


@dataclass(frozen=True)
class EngineBundle:
    module: torch.nn.Module
    metadata: dict
    calibration: bytes


def _environment() -> dict:
    import tensorrt
    import torch_tensorrt

    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "platform": platform.system(),
        "architecture": platform.machine(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "torch_tensorrt": torch_tensorrt.__version__,
        "tensorrt": tensorrt.__version__,
        "driver": Path("/sys/module/nvidia/version").read_text().strip(),
        "compute_capability": [gpu.major, gpu.minor],
    }


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT INT8 inference requires a CUDA GPU")


def _deserialize(plan: bytes, spec: EngineSpec):
    import tensorrt as trt
    import torch_tensorrt
    from torch_tensorrt.dynamo import CompilationSettings
    from torch_tensorrt.dynamo.runtime import PythonTorchTensorRTModule

    device = torch_tensorrt.Device(gpu_id=torch.cuda.current_device())
    settings = CompilationSettings(device=device)
    module = PythonTorchTensorRTModule(
        plan,
        input_binding_names=[spec.input_name],
        output_binding_names=["output0"],
        settings=settings,
    )
    for name, shape, mode in (
        (spec.input_name, spec.input_shape, trt.TensorIOMode.INPUT),
        ("output0", spec.output_shape, trt.TensorIOMode.OUTPUT),
    ):
        if (
            tuple(module.engine.get_tensor_shape(name)) != shape
            or module.engine.get_tensor_dtype(name) != trt.float32
            or module.engine.get_tensor_mode(name) != mode
        ):
            raise ValueError(f"unexpected TensorRT binding for {name}")
    return module


def load_engine_bundle(
    directory: Path,
    *,
    spec: EngineSpec,
    checkpoint_sha256: str | None = None,
    expected_model: str | None = None,
) -> EngineBundle:
    """Return the engine and the calibration bytes verified against its metadata."""
    _require_cuda()
    metadata = json.loads((directory / "metadata.json").read_text())
    if not isinstance(metadata, dict):
        raise ValueError("invalid engine metadata")
    model_name = metadata.get("model")
    if not isinstance(model_name, str) or model_name not in MODEL_NAMES:
        raise ValueError(f"unsupported model in engine metadata: {model_name!r}")
    if expected_model is not None and model_name != expected_model:
        raise ValueError(f"engine metadata does not match the {expected_model} model")
    if (
        checkpoint_sha256 is not None
        and metadata.get("checkpoint_sha256") != checkpoint_sha256
    ):
        raise ValueError("checkpoint SHA-256 mismatch")
    if metadata.get("environment") != _environment():
        raise ValueError("engine environment changed; build a new engine bundle")
    calibration = (directory / "calibration.json").read_bytes()
    if metadata.get("calibration_sha256") != hashlib.sha256(calibration).hexdigest():
        raise ValueError("calibration SHA-256 mismatch")
    plan = (directory / f"{model_name}.engine").read_bytes()
    if metadata.get("engine_sha256") != hashlib.sha256(plan).hexdigest():
        raise ValueError("engine SHA-256 mismatch")
    return EngineBundle(_deserialize(plan, spec), metadata, calibration)


def load_engine(directory: Path, *, spec: EngineSpec, expected_model: str | None = None):
    """Verify the local bundle and return its CUDA TensorRT module."""
    return load_engine_bundle(directory, spec=spec, expected_model=expected_model).module


def _is_affine_kernel(layer: dict, kind: str) -> bool:
    if kind == "Conv2d":
        return layer.get("ParameterType") == "Convolution"
    return kind == "Linear" and layer.get("LayerType", "").lower() in {
        "gemm", "matrixmultiply"
    }


def _kernel_precision(layer: dict) -> str:
    tactic = layer.get("TacticName", "").lower()
    # Tactics can have INT8 operands and FP32 accumulation or output.
    if re.search(r"(?:^|_)(?:int8|i8|s8)[a-z0-9]*(?:_|$)", tactic):
        return "INT8"
    operands = layer.get("Inputs", [])[:2]
    formats = [operand.get("Format/Datatype", "") for operand in operands]
    if layer.get("ParameterType") == "Convolution":
        formats = formats[:1] + [layer.get("Weights", {}).get("Type", "")]
    for dtype, precision in (("Int8", "INT8"), ("Half", "FP16"), ("Float", "FP32")):
        if len(formats) == 2 and all(re.search(rf"\b{dtype}\b", fmt) for fmt in formats):
            return precision
    return "unknown"


def _layer_report(layer_kinds: dict[str, str], inspection: dict) -> list[dict]:
    rows = []
    for name, kind in layer_kinds.items():
        # TensorRT may replace dots with underscores when naming fused layers.
        module_name = re.escape(name).replace(r"\.", "[._]")
        name_pattern = rf"(?<![\w.]){module_name}(?=/|_)"
        kernels = [
            layer for layer in inspection["Layers"]
            if _is_affine_kernel(layer, kind) and re.search(name_pattern, layer["Name"])
        ]
        rows.append({
            "module": name,
            "kind": kind,
            "engine_layers": [layer["Name"] for layer in kernels],
            "precision": _kernel_precision(kernels[0]) if len(kernels) == 1 else "unknown",
            "pytorch_fallback": False,
        })
    return rows


def _require_int8_layers(layers: list[dict]) -> None:
    unverified = [
        f"{layer['module']} ({layer['precision']})"
        for layer in layers
        if layer["precision"] != "INT8"
    ]
    if unverified:
        raise RuntimeError(f"TensorRT could not verify INT8 for: {', '.join(unverified)}")


def _write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def _build_bundle(
    checkpoint: Path,
    data_dir: Path,
    directory: Path,
    spec: EngineSpec,
    expected_model: str | None,
) -> dict:
    from .tensorrt_compile import compile_int8_engine

    checkpoint_hash = sha256(checkpoint)
    calibration = directory / "calibration.json"
    model_name, model, layer_kinds = prepare_model_for_engine(
        checkpoint, data_dir, calibration, expected_model=expected_model
    )
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError("checkpoint changed during calibration")
    if not layer_kinds:
        raise ValueError("at least one INT8 layer must be specified for verification")

    generator = torch.Generator().manual_seed(0)
    example = torch.randn(spec.input_shape, dtype=torch.float32, generator=generator).cuda()
    model = model.cuda()
    torch.cuda.synchronize(example.device)
    started = perf_counter()
    plan = compile_int8_engine(model, example, directory / "timing.cache")
    torch.cuda.synchronize(example.device)
    compile_ms = (perf_counter() - started) * 1000
    in_memory = _deserialize(plan, spec)
    inspection = json.loads(in_memory.get_layer_info())
    layers = _layer_report(layer_kinds, inspection)
    _require_int8_layers(layers)
    before = in_memory(example).cpu()
    del in_memory
    (directory / f"{model_name}.engine").write_bytes(plan)
    _write_json(directory / "metadata.json", {
        "model": model_name,
        "input_shape": spec.input_shape,
        "input_dtype": "float32",
        "checkpoint_sha256": checkpoint_hash,
        "calibration_sha256": sha256(calibration),
        "engine_sha256": hashlib.sha256(plan).hexdigest(),
        "compile_ms": compile_ms,
        "environment": _environment(),
    })

    reloaded = load_engine(directory, spec=spec, expected_model=model_name)
    after = reloaded(example).cpu()
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    report = {
        "reload_max_abs_diff": (before - after).abs().max().item(),
        "pytorch_fallback": False,
        "layers": layers,
    }
    _write_json(directory / "engine-inspection.json", inspection)
    _write_json(directory / "report.json", report)
    return report


def build_engine(
    checkpoint: Path,
    data_dir: Path,
    output: Path,
    *,
    spec: EngineSpec,
    expected_model: str | None = None,
) -> dict:
    """Publish a bundle after checking INT8 kernels and matching reloaded output."""
    _require_cuda()
    output = output.resolve()
    root = ARTIFACT_ROOT.resolve()
    if root not in output.parents:
        raise ValueError(f"output must be a subdirectory of {ARTIFACT_ROOT}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        report = _build_bundle(checkpoint, data_dir, bundle, spec, expected_model)
        bundle.rename(output)
    return report
