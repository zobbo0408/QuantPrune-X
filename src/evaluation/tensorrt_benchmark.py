"""Measure the GPU paths used by the TensorRT accuracy evaluation."""

from itertools import chain, islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from checkpoints import sha256
from data.cifar10 import MEAN, STD, test_loader
from quantization.tensorrt_engine import EngineSpec, load_engine_bundle
from quantization.tensorrt_model import prepare_reference

from .runtime import tf32_disabled
from .tensorrt_accuracy import METRICS, TARGET_CLASS, accuracy_differences_pp

CIFAR10_TEST_PAIRS = 250
WARMUP_REQUESTS = 50


def _load_inputs(data_dir: Path, *, batch_size: int) -> list[torch.Tensor]:
    loader = test_loader(data_dir, batch_size=batch_size, target=TARGET_CLASS)
    if len(loader.dataset) < CIFAR10_TEST_PAIRS:
        raise ValueError(f"benchmark requires {CIFAR10_TEST_PAIRS} CIFAR-10 test samples")

    inputs = []
    for clean, _, triggered, _ in islice(loader, CIFAR10_TEST_PAIRS):
        inputs.extend((clean, triggered))
    return inputs


def _request_ms(model, inputs: torch.Tensor, device: torch.device) -> float:
    started = perf_counter()
    model(inputs.to(device)).cpu()
    torch.cuda.synchronize(device)
    return (perf_counter() - started) * 1000


def _gpu_forward_times_ms(model, cpu_inputs, device: torch.device) -> list[float]:
    gpu_inputs = [inputs.to(device) for inputs in cpu_inputs]
    stream = torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for inputs in chain(gpu_inputs[:WARMUP_REQUESTS], gpu_inputs):
        start.record(stream)
        model(inputs)
        # The TensorRT wrapper makes the caller stream wait for the engine stream.
        end.record(stream)
        end.synchronize()
        times.append(start.elapsed_time(end))
    return times[WARMUP_REQUESTS:]


def _latency_percentiles(times_ms: list[float]) -> dict[str, float]:
    p50, p95 = np.percentile(times_ms, (50, 95), method="linear")
    return {"p50": float(p50), "p95": float(p95)}


def _free_memory_bytes(device: torch.device) -> int:
    torch.cuda.synchronize(device)
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return free_bytes


def _measure_model(model, cpu_inputs, device: torch.device, *, free_before: int) -> dict:
    model.eval()
    torch.cuda.synchronize(device)
    first_request_ms = _request_ms(model, cpu_inputs[0], device)
    for inputs in cpu_inputs[:WARMUP_REQUESTS]:
        _request_ms(model, inputs, device)
    memory_mib = (free_before - _free_memory_bytes(device)) / (1024**2)

    started = perf_counter()
    transfer_times_ms = [_request_ms(model, inputs, device) for inputs in cpu_inputs]
    throughput = len(cpu_inputs) / (perf_counter() - started)
    gpu_times_ms = _gpu_forward_times_ms(model, cpu_inputs, device)
    return {
        "latency_ms": {
            "gpu_forward": _latency_percentiles(gpu_times_ms),
            "with_transfers": _latency_percentiles(transfer_times_ms),
        },
        "sequential_requests_per_second": throughput,
        "gpu_memory_after_warmup_mib": memory_mib,
        "first_request_ms": first_request_ms,
    }


def _latency_change_percent(pytorch: dict, tensorrt: dict) -> dict:
    return {
        scope: {
            percentile: 100 * (tensorrt[scope][percentile] - baseline) / baseline
            for percentile, baseline in percentiles.items()
        }
        for scope, percentiles in pytorch.items()
    }


def _read_accuracy_report(path: Path, provenance: dict) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("provenance") != provenance:
        raise ValueError("accuracy report does not match the checkpoint, calibration and engine SHA-256")

    try:
        results = {
            backend: {metric: report["results"][backend][metric] for metric in METRICS}
            for backend in ("pytorch_qdq", "tensorrt_int8")
        }
    except (KeyError, TypeError) as error:
        raise ValueError("accuracy report is missing the two paths' accuracy metrics") from error
    for metrics in results.values():
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in metrics.values()):
            raise ValueError("accuracy report metrics must be proportions between 0 and 1")

    return {"results": results, "tensorrt_minus_pytorch_qdq_pp": accuracy_differences_pp(results)}


@torch.inference_mode()
def benchmark_tensorrt(
    checkpoint: Path,
    engine_dir: Path,
    data_dir: Path,
    *,
    spec: EngineSpec,
    expected_model: str | None = None,
    accuracy_report: Path | None = None,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT INT8 inference requires a CUDA GPU")

    device = torch.device("cuda", torch.cuda.current_device())
    batch_size = spec.input_shape[0]
    inputs = _load_inputs(data_dir, batch_size=batch_size)
    checkpoint_hash = sha256(checkpoint)
    with tf32_disabled():
        free_before = _free_memory_bytes(device)
        bundle = load_engine_bundle(
            engine_dir, spec=spec, checkpoint_sha256=checkpoint_hash, expected_model=expected_model
        )
        model_name = bundle.metadata["model"]
        provenance = {
            "checkpoint_sha256": checkpoint_hash,
            "calibration_sha256": bundle.metadata["calibration_sha256"],
            "engine_sha256": bundle.metadata["engine_sha256"],
        }
        accuracy = _read_accuracy_report(accuracy_report, provenance) if accuracy_report else None
        tensorrt = _measure_model(bundle.module, inputs, device, free_before=free_before)
        compile_ms = bundle.metadata.get("compile_ms")
        calibration = bundle.calibration

        # Release the engine and cached input buffers before measuring the reference's memory.
        del bundle
        torch.cuda.empty_cache()
        free_before = _free_memory_bytes(device)
        reference = prepare_reference(checkpoint, calibration, model_name=model_name)
        if sha256(checkpoint) != checkpoint_hash:
            raise ValueError("checkpoint changed while loading the PyTorch reference")
        pytorch = _measure_model(reference.to(device), inputs, device, free_before=free_before)

    return {
        "model": model_name,
        "dataset": "cifar10-test",
        "conditions": {
            "batch_size": batch_size,
            "input_shape": spec.input_shape,
            "sample_indices": list(range(CIFAR10_TEST_PAIRS)),
            "input_order": ["clean", "triggered"],
            "normalization": {"mean": MEAN, "std": STD},
            "backend_order": ["tensorrt_int8", "pytorch_qdq"],
            "warmup_requests_per_scope": WARMUP_REQUESTS,
            "measured_requests_per_scope": len(inputs),
            "tf32": False,
        },
        "provenance": provenance,
        "results": {"pytorch_qdq": pytorch, "tensorrt_int8": tensorrt},
        "tensorrt_vs_pytorch_qdq_latency_change_percent": _latency_change_percent(
            pytorch["latency_ms"], tensorrt["latency_ms"]
        ),
        "tensorrt_compile_ms": compile_ms,
        "accuracy": accuracy,
    }
