"""Compile TensorRT INT8 engines with explicit Q/DQ boundaries."""

from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
import torch_tensorrt
from torch_tensorrt.dynamo.conversion import dynamo_tensorrt_converter
from torch_tensorrt.dynamo.conversion.converter_utils import get_trt_tensor

from .tensorrt_qdq import INT8_QDQ_INPUTS


@dynamo_tensorrt_converter(INT8_QDQ_INPUTS)
def convert_int8_qdq_inputs(ctx, target, args, kwargs, name):
    activation, weight_codes, activation_scale, weight_scale = args
    activation_scale = get_trt_tensor(
        ctx, np.asarray(activation_scale, dtype=np.float32), f"{name}_activation_scale"
    )
    weight_scale = get_trt_tensor(
        ctx, np.asarray(weight_scale, dtype=np.float32), f"{name}_weight_scale"
    )
    weights = get_trt_tensor(ctx, weight_codes, f"{name}_weight_codes")

    quantized = ctx.net.add_quantize(activation, activation_scale, trt.DataType.INT8)
    activation_dq = ctx.net.add_dequantize(
        quantized.get_output(0), activation_scale, trt.DataType.FLOAT
    )
    weight_dq = ctx.net.add_dequantize(weights, weight_scale, trt.DataType.FLOAT)
    activation_dq.name = f"{name}_activation_dq"
    weight_dq.name = f"{name}_weight_dq"
    return activation_dq.get_output(0), weight_dq.get_output(0)


def compile_int8_engine(
    model: torch.nn.Module, example: torch.Tensor, timing_cache: Path
) -> bytes:
    exported = torch.export.export(model, (example,), strict=True)
    return torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
        exported,
        inputs=[example],
        enabled_precisions={torch.float32, torch.int8},
        device=torch_tensorrt.Device(gpu_id=example.device.index),
        disable_tf32=True,
        require_full_compilation=True,
        debug=True,  # Torch-TensorRT 2.7 enables detailed inspection in debug mode.
        timing_cache_path=str(timing_cache),
    )
