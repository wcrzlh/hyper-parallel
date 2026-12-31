# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Opt-in Qwen3.6 GQA training replacements for the HyperParallel planner.

Only the selected instances are changed. Preserve the HF types, shared
parameters and checkpoint keys. Unsupported inputs use their source path.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Mapping
from importlib import import_module
from types import MethodType
from typing import Any

# These factories bind the HF modules and the native autograd implementations.
import torch  # pylint: disable=forbidden-backend-import
from torch import nn  # pylint: disable=forbidden-backend-import
from torch.nn import functional as F  # pylint: disable=forbidden-backend-import
from transformers import AttentionInterface
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeAttention,
    Qwen3_5MoeGatedDeltaNet,
    Qwen3_5MoeRMSNorm,
    Qwen3_5MoeRMSNormGated,
)

from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.components.modules.gdn_triton import TritonGDN
from hyper_parallel.models.replacement import module_replacement

from .attention import CacheKey, causal_attention
from .dispatch import record
from .geometry import MAX_SEQUENCE, MIN_SEQUENCE

_ATTENTION = "hp_qwen36_causal_prefix"
_NPU = "hyper_parallel.models.qwen3_6_moe._npu"
_Context = Mapping[str, Any]
logger = logging.getLogger(__name__)


def _has_forward_proxy(module):
    return "forward" in vars(module) or getattr(module, "_hf_hook", None) is not None


def _keep_original(module, module_fqn):
    # A shallow copy would retain a method bound to the old instance.
    # Rebinding it to a fast path would discard the caller's transformation.
    if not _has_forward_proxy(module):
        return False
    logger.warning("Keeping original forward for wrapped module %s", module_fqn or type(module).__name__)
    return True


def _norm_forward(self, x):
    name = "qnorm" if x.ndim == 4 else "rms"
    if not self.training:
        reason = "inference"
    elif x.device.type != "npu" or x.dtype != torch.bfloat16 or self.weight.dtype != x.dtype:
        reason = "device_or_dtype"
    elif x.ndim not in (3, 4) or x.shape[2:] not in ((2048,), (16, 256)) or not 0 < x.numel() < 2**31:
        reason = "shape"
    elif not MIN_SEQUENCE <= x.shape[1] <= MAX_SEQUENCE:
        reason = "sequence"
    else:
        record(name)
        return import_module(f"{_NPU}.norm").normalize(x, self.weight, self.eps)
    record(name, reason)
    return Qwen3_5MoeRMSNorm.forward(self, x)


@module_replacement
def dense_rms_norm(*, module: nn.Module, module_fqn: str = "", context: _Context | None = None) -> nn.Module:
    """Fuse the Qwen offset RMSNorm, keeping weight reduction in source order.

    Args:
        module: Original offset RMSNorm. Gated norms have a different weight convention.
        module_fqn: Name selected by the replacement planner.
        context: Optional planner metadata.

    Returns:
        A module of the same type sharing the original weight.
    """
    del context
    if module.__class__ is not Qwen3_5MoeRMSNorm:
        raise TypeError(f"{module_fqn}: expected a Qwen3_5MoeRMSNorm")
    if _keep_original(module, module_fqn):
        return module
    result = copy.copy(module)
    result.forward = MethodType(_norm_forward, result)
    return result


@module_replacement
def causal_gqa(
    *,
    module: nn.Module,
    module_fqn: str = "",
    context: _Context | None = None,
    cache_attention: bool = False,
    cache_budget_mib: int | None = None,
) -> nn.Module:
    """Select Q-Norm and tiled SDPA on this decoder only, leaving K-Norm unchanged.

    Args:
        module: The original GQA module configured for SDPA.
        module_fqn: Name selected by the replacement planner.
        context: Planner metadata forwarded to the query normalization replacement.
        cache_attention: Reuse FA output and softmax statistics when HP replays this layer.
        cache_budget_mib: Optional ceiling on live cached FA results per process and device.
            Use the same ceiling for all enabled layers. Zero forces recomputation.

    Returns:
        A GQA module preserving the original projections and cache interface.
    """
    if module.__class__ is not Qwen3_5MoeAttention or module.config._attn_implementation != "sdpa":
        raise TypeError(f"{module_fqn}: expected Qwen3_5MoeAttention configured for SDPA")
    if not isinstance(cache_attention, bool):
        raise TypeError(f"{module_fqn}: cache_attention must be a boolean")
    if cache_budget_mib is not None and (cache_budget_mib.__class__ is not int or cache_budget_mib < 0):
        raise ValueError(f"{module_fqn}: cache_budget_mib must be a nonnegative integer")
    if _keep_original(module, module_fqn):
        return module
    result = copy.copy(module)
    # Keep SDPA mask construction on the model. Only this attention's dispatch
    # key changes. Do not mutate a config shared with another decoder or MTP.
    result.config = copy.copy(module.config)
    AttentionInterface.register(_ATTENTION, causal_attention)
    result.config._attn_implementation = _ATTENTION
    # The same layer index can occur in both the language backbone and MTP.
    # Only the key belongs to the module. Tensor storage belongs to the checkpoint.
    limit = None if cache_budget_mib is None else cache_budget_mib * 1024**2
    result._hp_fa_cache_key = CacheKey(limit) if cache_attention else None
    result._modules = module._modules.copy()
    result.q_norm = dense_rms_norm(module=module.q_norm, module_fqn=f"{module_fqn}.q_norm", context=context)
    return result


def _standard_gdn(module):
    return (
        module.causal_conv1d_fn is None
        and module.conv1d.__class__ is nn.Conv1d
        and module.conv1d.padding_mode == "zeros"
        and module.norm.__class__ is Qwen3_5MoeRMSNormGated
        and module.activation == "silu"
        and (module.num_k_heads, module.num_v_heads, module.head_k_dim, module.head_v_dim) == (16, 32, 128, 128)
        and module.conv1d.weight.shape == (8192, 1, 4)
        and module.conv1d.bias is None
        and module.conv1d.groups == 8192
        and module.conv1d.padding == (3,)
        and module.conv1d.stride == module.conv1d.dilation == (1,)
    )


def _needs_child_calls(module):
    # Fusion reads both weights directly. Preserve call hooks (including
    # sharding and gradient hooks) and instance-level forward overrides.
    for child in (module.conv1d, module.norm):
        if _has_forward_proxy(child):
            return True
        for hooks in ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks"):
            if getattr(child, hooks, None) or getattr(nn.modules.module, f"_global{hooks}", None):
                return True
    return False


def _can_fuse_gdn(module, hidden, cache, mask, kwargs):
    if not module.training or cache is not None:
        reason = "inference_or_cache"
    elif mask is not None:
        reason = "mask"
    elif any(kwargs.get(key) is not None for key in ("seq_idx", "cu_seq_lens_q", "cu_seq_lens_k")):
        reason = "packed"
    elif len(hidden.shape) != 3 or hidden.shape[0] != 1 or hidden.shape[2] != 2048:
        reason = "shape"
    elif not MIN_SEQUENCE <= hidden.shape[1] <= MAX_SEQUENCE:
        reason = "sequence"
    elif _needs_child_calls(module):
        reason = "child_hook"
    elif hidden.device.type != "npu" or not (
        hidden.dtype == module.conv1d.weight.dtype == module.norm.weight.dtype == torch.bfloat16
    ):
        reason = "device_or_dtype"
    elif os.getenv("FLA_USE_FAST_OPS", "0") != "0" or not _standard_gdn(module):
        reason = "implementation"
    else:
        reason = None
    record("gdn", reason)
    return reason is None


def _linear_forward(self, *args, **kwargs):
    # HF's force_accelerate_hooks("conv1d") exposes *args and **kwargs.
    # Delegate offload to that wrapper exactly once, before reading weights.
    if any(getattr(child, "_hf_hook", None) is not None for child in (self.conv1d, self.norm)):
        record("gdn", "offload_hook")
        return Qwen3_5MoeGatedDeltaNet.forward(self, *args, **kwargs)
    return _dense_or_reference(self, *args, **kwargs)


def _dense_or_reference(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    if not _can_fuse_gdn(self, hidden_states, cache_params, attention_mask, kwargs):
        return Qwen3_5MoeGatedDeltaNet.forward(
            self,
            hidden_states,
            cache_params=cache_params,
            attention_mask=attention_mask,
            **kwargs,
        )
    qkv = self.in_proj_qkv(hidden_states)
    z = self.in_proj_z(hidden_states)
    beta = self.in_proj_b(hidden_states).sigmoid()
    a = self.in_proj_a(hidden_states)
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)  # pylint: disable=not-callable
    output = import_module(f"{_NPU}.gdn").delta_rule(qkv, self.conv1d.weight, g, beta)
    gated = import_module(f"{_NPU}.norm").normalize(
        output.reshape(-1, 128),
        self.norm.weight,
        self.norm.variance_epsilon,
        z.reshape(-1, 128),
    )
    return self.out_proj(gated.reshape(*hidden_states.shape[:2], -1))


@module_replacement
def dense_gdn(*, module: nn.Module, module_fqn: str = "", context: _Context | None = None) -> nn.Module:
    """Select the dense head-major implementation with TritonGDN as the NPU fallback.

    Args:
        module: Original gated delta network.
        module_fqn: Name selected by the replacement planner.
        context: Metadata for the existing TritonGDN factory.

    Returns:
        An instance sharing all source parameters, including the convolution filter.
    """
    if module.__class__ is not Qwen3_5MoeGatedDeltaNet:
        raise TypeError(f"{module_fqn}: expected Qwen3_5MoeGatedDeltaNet")
    if _keep_original(module, module_fqn):
        return module
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return copy.copy(module)
    # Register the packed inverse before the optional SAC policy is constructed.
    import_module(f"{_NPU}.gdn")
    result = TritonGDN(module=module, module_fqn=module_fqn, context=context)
    result.forward = MethodType(_linear_forward, result)
    return result


def _vocab_loss(hidden, labels, weight, chunk_size=1024, ignore_index=-100):
    if chunk_size.__class__ is not int or not 0 < chunk_size <= 2048:
        record("ce", "chunk_size")
        return chunked_cross_entropy(hidden, labels, weight, chunk_size, ignore_index)
    if (
        hidden.device.type == "npu"
        and labels.device == weight.device == hidden.device
        and hidden.dtype == weight.dtype == torch.bfloat16
        and labels.dtype == torch.long
        and hidden.ndim == 3
        and hidden.shape[0] == 1
        and hidden.shape[1] > 0
        and hidden.shape[-1] == 2048
        and weight.shape == (248320, 2048)
        and labels.shape == hidden.shape[:2]
        and ignore_index.__class__ is int
        and -(2**31) <= ignore_index < 2**31
    ):
        record("ce")
        return import_module(f"{_NPU}.vocab").ChunkLoss.apply(hidden, weight, labels, chunk_size, ignore_index)
    record("ce", "input_contract")
    return chunked_cross_entropy(hidden, labels, weight, chunk_size, ignore_index)


@module_replacement
def chunk_loss_head(*, module: nn.Module, module_fqn: str = "", context: _Context | None = None) -> nn.Module:
    """Select the fused loss for a full vocabulary shared by the main and MTP branches.

    Args:
        module: Full, bias-free vocabulary head.
        module_fqn: Name selected by the replacement planner.
        context: Optional planner metadata.

    Returns:
        A head whose normal forward is unchanged. Only chunked loss calls the new implementation.
    """
    del context
    if module.__class__ is not nn.Linear or module.bias is not None:
        raise TypeError(f"{module_fqn}: expected a bias-free vocabulary projection")
    if _keep_original(module, module_fqn):
        return module
    result = copy.copy(module)
    result._hp_chunked_cross_entropy = _vocab_loss
    return result
