"""Explicit INT8 input boundaries shared by PyTorch export and TensorRT."""

import torch

INT8_MIN = -128
INT8_MAX = 127


@torch.library.custom_op("quantprune::int8_qdq_inputs", mutates_args=())
def int8_qdq_inputs(
    activation: torch.Tensor,
    weight_codes: torch.Tensor,
    activation_scale: float,
    weight_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep both outputs dependent on the runtime input in the exported graph.
    # Torch-TensorRT 2.7 otherwise folds a weight-only DQ into an FP32 constant.
    codes = (activation / activation_scale).round().clamp(INT8_MIN, INT8_MAX)
    return codes * activation_scale, weight_codes.float() * weight_scale


@int8_qdq_inputs.register_fake
def _fake_int8_qdq_inputs(activation, weight_codes, activation_scale, weight_scale):
    return torch.empty_like(activation), torch.empty_like(
        weight_codes, dtype=torch.float32
    )


INT8_QDQ_INPUTS = torch.ops.quantprune.int8_qdq_inputs.default
