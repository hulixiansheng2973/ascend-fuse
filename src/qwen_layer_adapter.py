"""Inference-only Qwen3 adapter for Transformers 5.3.0.

The context temporarily replaces the forwards on ONE model instance. Do not
share it between inference threads or request hidden-state capture in cross
mode, where the state between layers is a pair rather than a single tensor.
"""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

from src.ascend_impl import add_rmsnorm_npu_split, add_rmsnorm_npu_fused


PATHS = ("native", "split", "fused", "cross_split", "cross_fused")


def _add_norm(op, x, residual, norm):
    return op(x, residual, norm.weight, norm.variance_epsilon)


def _layer_forward(layer, op, cross, first):
    def forward(hidden_states, **kwargs):
        if cross and not first:
            # Previous MLP result and previous post-attention residual.
            x, residual = hidden_states
            h, residual = _add_norm(op, x, residual, layer.input_layernorm)
        else:
            residual = hidden_states
            h = layer.input_layernorm(hidden_states)

        # Pass unchanged masks, RoPE, positions, cache and use_cache through.
        attention, _ = layer.self_attn(hidden_states=h, **kwargs)
        h, residual = _add_norm(op, attention, residual, layer.post_attention_layernorm)
        mlp = layer.mlp(h)
        if cross:
            return mlp, residual  # addition is deferred, never repeated
        return residual + mlp

    return forward


@contextmanager
def adapted(model, path):
    """native=HF; split/fused=post-attention; cross_*=also post-MLP."""
    if path not in PATHS or model.config.model_type != "qwen3" or model.training:
        raise ValueError("Use an eval-mode Qwen3 causal LM and a supported path")
    if path == "native":
        yield
        return
    cross = path.startswith("cross_")
    op = add_rmsnorm_npu_fused if path.endswith("fused") else add_rmsnorm_npu_split
    base = model.model
    with ExitStack() as patches:
        for i, layer in enumerate(base.layers):
            fwd = _layer_forward(layer, op, cross, i == 0)
            patches.enter_context(patch.object(layer, "forward", fwd))
        if cross:
            def final_norm(state):
                mlp, residual = state
                return _add_norm(op, mlp, residual, base.norm)[0]
            patches.enter_context(patch.object(base.norm, "forward", final_norm))
        yield
