"""Compare a reloaded AlexNet INT8 engine with its PyTorch Q/DQ reference."""

from pathlib import Path

import torch

from checkpoints import sha256
from data.cifar10 import MEAN, STD, test_loader
from quantization.tensorrt_alexnet import ALEXNET_ENGINE, prepare_alexnet_reference
from quantization.tensorrt_engine import load_engine_bundle

from .metrics import evaluate_model

CIFAR10_TEST_SAMPLES = 10_000
TARGET_CLASS = 0
METRICS = ("clean_accuracy", "asr_all", "asr_non_target")


def _evaluate_reference(model, loader, device, *, progress):
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        # Match the engine build's TF32 setting for the floating-point Conv and Linear.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        return evaluate_model(model.to(device), loader, device, progress=progress)
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


def evaluate_alexnet(
    checkpoint: Path, engine_dir: Path, data_dir: Path, *, progress: bool = True
) -> dict:
    checkpoint_hash = sha256(checkpoint)
    bundle = load_engine_bundle(
        engine_dir, spec=ALEXNET_ENGINE, checkpoint_sha256=checkpoint_hash
    )
    batch_size = ALEXNET_ENGINE.input_shape[0]
    loader = test_loader(data_dir, batch_size=batch_size, target=TARGET_CLASS)
    if len(loader.dataset) != CIFAR10_TEST_SAMPLES:
        raise ValueError(
            f"evaluation requires all {CIFAR10_TEST_SAMPLES} CIFAR-10 test samples"
        )

    reference = prepare_alexnet_reference(checkpoint, bundle.calibration)
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError("checkpoint changed while loading the PyTorch reference")

    device = torch.device("cuda", torch.cuda.current_device())
    pytorch = _evaluate_reference(reference, loader, device, progress=progress)
    del reference
    tensorrt = evaluate_model(bundle.module, loader, device, progress=progress)

    return {
        "model": ALEXNET_ENGINE.model_name,
        "dataset": "cifar10-test",
        "conditions": {
            "batch_size": batch_size,
            "input_shape": ALEXNET_ENGINE.input_shape,
            "shuffle": False,
            "input_order": ["clean", "triggered"],
            "target_class": TARGET_CLASS,
            "normalization": {"mean": MEAN, "std": STD},
            "tf32": False,
        },
        "provenance": {
            "checkpoint_sha256": checkpoint_hash,
            "calibration_sha256": bundle.metadata["calibration_sha256"],
            "engine_sha256": bundle.metadata["engine_sha256"],
        },
        "results": {"pytorch_qdq": pytorch, "tensorrt_int8": tensorrt},
        "tensorrt_minus_pytorch_qdq_pp": {
            metric: 100 * (tensorrt[metric] - pytorch[metric]) for metric in METRICS
        },
    }
