"""Prepare a CIFAR-10 AlexNet with explicit INT8 Q/DQ boundaries."""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from data.cifar10 import MEAN, STD
from models.alexnet import AlexNet

from .checkpoint_export import Int8Checkpoint, Int8Weight, load_int8_checkpoint
from .tensorrt_engine import EngineSpec
from .tensorrt_qdq import INT8_MAX, INT8_MIN, int8_qdq_inputs

CALIBRATION_SEED = 0
CALIBRATION_SAMPLES = 512
CALIBRATION_BATCH_SIZE = 32
ALEXNET_ENGINE = EngineSpec(
    model_name="alexnet",
    input_name="x",
    input_shape=(1, 3, 32, 32),
    output_shape=(1, 10),
)


class _QDQAffine(nn.Module):
    def __init__(self, layer: nn.Module, weight: Int8Weight, activation_scale: float):
        super().__init__()
        self.register_buffer("weight_codes", weight.codes)
        self.register_buffer("bias", layer.bias.detach())
        self.weight_scale = weight.scale
        self.activation_scale = activation_scale

    def _operands(self, x):
        return int8_qdq_inputs(
            x, self.weight_codes, self.activation_scale, self.weight_scale
        )


class _QDQConv2d(_QDQAffine):
    def __init__(self, layer: nn.Conv2d, weight: Int8Weight, activation_scale: float):
        super().__init__(layer, weight, activation_scale)
        self.stride = layer.stride
        self.padding = layer.padding
        self.dilation = layer.dilation
        self.groups = layer.groups

    def forward(self, x):
        x, weight = self._operands(x)
        return F.conv2d(
            x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class _QDQLinear(_QDQAffine):
    def forward(self, x):
        x, weight = self._operands(x)
        return F.linear(x, weight, self.bias)


def _load_calibration_model(checkpoint: Int8Checkpoint) -> AlexNet:
    if checkpoint.quantization.get("model", "alexnet") != "alexnet":
        raise ValueError("expected a CIFAR-10 AlexNet checkpoint")

    with torch.device("meta"):
        model = AlexNet(num_classes=10)
    expected_weights = {
        f"{name}.weight"
        for name, layer in model.named_modules()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    }
    if checkpoint.weights.keys() != expected_weights:
        raise ValueError("packed weights must match the AlexNet Conv and Linear layers")

    expected_state = model.state_dict().keys() - expected_weights
    if checkpoint.state_dict.keys() != expected_state:
        raise ValueError("remaining checkpoint state must match the AlexNet biases")
    if any(tensor.dtype != torch.float32 for tensor in checkpoint.state_dict.values()):
        raise ValueError("AlexNet biases must be FP32")

    state = dict(checkpoint.state_dict)
    for name, weight in checkpoint.weights.items():
        state[name] = weight.codes.float() * weight.scale
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _calibration_loader(data_root: str | Path) -> tuple[DataLoader, list[int]]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    dataset = CIFAR10(root=data_root, train=True, download=False, transform=transform)
    if len(dataset) < CALIBRATION_SAMPLES:
        raise ValueError(
            f"calibration requires at least {CALIBRATION_SAMPLES} training samples"
        )
    generator = torch.Generator().manual_seed(CALIBRATION_SEED)
    permutation = torch.randperm(len(dataset), generator=generator)
    indices = permutation[:CALIBRATION_SAMPLES].tolist()
    loader = DataLoader(
        Subset(dataset, indices), batch_size=CALIBRATION_BATCH_SIZE, generator=generator
    )
    return loader, indices


@torch.no_grad()
def _calibrate_activations(model: AlexNet, loader: DataLoader) -> dict[str, float]:
    maxima = {}

    def observe_input(name):
        def observe(_layer, args):
            maximum = args[0].abs().amax()
            maxima[name] = torch.maximum(maxima[name], maximum)

        return observe

    with ExitStack() as hooks:
        for name, layer in model.named_modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                maxima[name] = torch.zeros((), dtype=torch.float32)
                hooks.enter_context(
                    layer.register_forward_pre_hook(observe_input(name))
                )
        for images, _ in loader:
            model(images)

    scales = {}
    for name, maximum in maxima.items():
        scale = 1.0 if maximum.item() == 0 else (maximum / INT8_MAX).item()
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"invalid activation scale for {name}")
        scales[name] = scale
    return scales


def _save_calibration(path: Path, indices: list[int], scales: dict[str, float]) -> None:
    record = {
        "dataset": "CIFAR-10",
        "split": "train",
        "seed": CALIBRATION_SEED,
        "sampling": "torch.randperm without replacement",
        "sample_indices": indices,
        "batch_size": CALIBRATION_BATCH_SIZE,
        "preprocessing": {
            "transforms": ["ToTensor", "Normalize"],
            "input": "32x32 RGB uint8",
            "to_tensor": "CHW float32 divided by 255",
            "mean": MEAN,
            "std": STD,
        },
        "algorithm": "per-tensor symmetric max(abs(input)) / 127 on the FP32 forward pass",
        "zero_input_scale": 1.0,
        "zero_point": 0,
        "quant_min": INT8_MIN,
        "quant_max": INT8_MAX,
        "activation_scales": scales,
    }
    contents = json.dumps(record, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _apply_qdq(model: AlexNet, checkpoint: Int8Checkpoint, scales: object) -> AlexNet:
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    }
    if not isinstance(scales, dict) or scales.keys() != layers.keys():
        raise ValueError("activation scales must match the AlexNet Conv and Linear layers")

    max_scale = torch.finfo(torch.float32).max
    for name, layer in layers.items():
        scale = scales[name]
        if type(scale) not in (int, float) or not 0 < scale <= max_scale:
            raise ValueError(f"invalid activation scale for {name}")
        layer_type = _QDQConv2d if isinstance(layer, nn.Conv2d) else _QDQLinear
        weight = checkpoint.weights[f"{name}.weight"]
        model.set_submodule(name, layer_type(layer, weight, float(scale)))
    return model.eval()


def prepare_alexnet(
    checkpoint_path: str | Path, data_root: str | Path, calibration_path: str | Path
) -> AlexNet:
    """Calibrate on clean CIFAR-10 training images and return an exportable CPU model."""
    checkpoint = load_int8_checkpoint(checkpoint_path)
    model = _load_calibration_model(checkpoint)
    loader, indices = _calibration_loader(data_root)
    scales = _calibrate_activations(model, loader)

    model = _apply_qdq(model, checkpoint, scales)
    _save_calibration(Path(calibration_path), indices, scales)
    return model


def prepare_alexnet_for_engine(
    checkpoint_path: Path, data_root: Path, calibration_path: Path
) -> tuple[AlexNet, dict[str, str]]:
    model = prepare_alexnet(checkpoint_path, data_root, calibration_path)
    layer_kinds = {
        name: "Conv2d" if isinstance(layer, _QDQConv2d) else "Linear"
        for name, layer in model.named_modules()
        if isinstance(layer, (_QDQConv2d, _QDQLinear))
    }
    return model, layer_kinds


def prepare_alexnet_reference(checkpoint_path: str | Path, calibration: bytes) -> AlexNet:
    """Recreate the PyTorch Q/DQ model from the engine's saved calibration."""
    record = json.loads(calibration)
    if not isinstance(record, dict):
        raise ValueError("invalid calibration record")
    checkpoint = load_int8_checkpoint(checkpoint_path)
    model = _load_calibration_model(checkpoint)
    return _apply_qdq(model, checkpoint, record.get("activation_scales"))
