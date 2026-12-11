"""Compare a reloaded INT8 engine with its PyTorch Q/DQ reference."""

from pathlib import Path

import torch

from checkpoints import sha256
from data.cifar10 import MEAN, STD, test_loader
from quantization.tensorrt_engine import EngineSpec, load_engine_bundle
from quantization.tensorrt_model import prepare_reference

from .metrics import evaluate_model
from .runtime import tf32_disabled

CIFAR10_TEST_SAMPLES = 10_000
TARGET_CLASS = 0
METRICS = ("clean_accuracy", "asr_all", "asr_non_target")


def accuracy_differences_pp(results: dict) -> dict:
    pytorch = results["pytorch_qdq"]
    tensorrt = results["tensorrt_int8"]
    return {metric: 100 * (tensorrt[metric] - pytorch[metric]) for metric in METRICS}


def evaluate_tensorrt(
    checkpoint: Path,
    engine_dir: Path,
    data_dir: Path,
    *,
    spec: EngineSpec,
    expected_model: str | None = None,
    progress: bool = True,
) -> dict:
    checkpoint_hash = sha256(checkpoint)
    bundle = load_engine_bundle(
        engine_dir, spec=spec, checkpoint_sha256=checkpoint_hash, expected_model=expected_model
    )
    model_name = bundle.metadata["model"]
    batch_size = spec.input_shape[0]
    loader = test_loader(data_dir, batch_size=batch_size, target=TARGET_CLASS)
    if len(loader.dataset) != CIFAR10_TEST_SAMPLES:
        raise ValueError(
            f"evaluation requires all {CIFAR10_TEST_SAMPLES} CIFAR-10 test samples"
        )

    reference = prepare_reference(checkpoint, bundle.calibration, model_name=model_name)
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
        "model": model_name,
        "dataset": "cifar10-test",
        "conditions": {
            "batch_size": batch_size,
            "input_shape": spec.input_shape,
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
