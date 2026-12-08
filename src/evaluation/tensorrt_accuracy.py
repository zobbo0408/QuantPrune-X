"""Compare a reloaded AlexNet INT8 engine with its PyTorch Q/DQ reference."""

from pathlib import Path

import torch

from checkpoints import sha256
from data.cifar10 import MEAN, STD, test_loader
from quantization.tensorrt_alexnet import ALEXNET_ENGINE, prepare_alexnet_reference
from quantization.tensorrt_engine import load_engine_bundle

from .metrics import evaluate_model
from .runtime import tf32_disabled

CIFAR10_TEST_SAMPLES = 10_000
TARGET_CLASS = 0
METRICS = ("clean_accuracy", "asr_all", "asr_non_target")


def accuracy_differences_pp(results: dict) -> dict:
    pytorch = results["pytorch_qdq"]
    tensorrt = results["tensorrt_int8"]
    return {metric: 100 * (tensorrt[metric] - pytorch[metric]) for metric in METRICS}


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
    # Match the engine build's TF32 setting for the floating-point Conv and Linear.
    with tf32_disabled():
        pytorch = evaluate_model(reference.to(device), loader, device, progress=progress)
    del reference
    tensorrt = evaluate_model(bundle.module, loader, device, progress=progress)
    results = {"pytorch_qdq": pytorch, "tensorrt_int8": tensorrt}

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
        "results": results,
        "tensorrt_minus_pytorch_qdq_pp": accuracy_differences_pp(results),
    }
