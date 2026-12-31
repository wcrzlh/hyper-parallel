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
"""Causal Qwen3.6 GQA with prefix-limited queries and a single shared-KV reduction."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from threading import Lock
from typing import Any
from weakref import WeakSet

import torch  # pylint: disable=forbidden-backend-import
from torch.autograd.function import once_differentiable  # pylint: disable=forbidden-backend-import
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from hyper_parallel.core.activation_memory import get_recompute_state
from hyper_parallel.core.activation_memory.reentrant_exclude import current_frame

from ._npu.storage import has_dense_storage, has_dispatch_mode
from .dispatch import record
from .geometry import MAX_SEQUENCE, MIN_SEQUENCE

_QUERY_TILE = 4096
_HEAD_DIM = 256
_HEADS = 16
_KV_HEADS = 2
_SCALE = _HEAD_DIM**-0.5


def _prefixes(length: int) -> Iterator[tuple[int, int]]:
    """Anchor every query tile to token zero, including a short final tile.

    A short first tile shifts subsequent query starts relative to the native
    attention blocks. At non-aligned lengths this changes BF16 rounding.
    """
    # At 32K and up the smaller tile bounds the scratch for each CANN
    # call and avoids extra work on future keys. Backward stays full length.
    tile = 2048 if length >= 32768 else _QUERY_TILE
    for start in reversed(range(0, length, tile)):
        yield start, min(start + tile, length)


def _fallback_reason(query, key, value, mask, dropout, scale, causal):
    if mask is not None:
        return "mask"
    if not causal or dropout or scale not in (None, _SCALE):
        return "attention_options"
    if query.ndim != 4:
        return "shape"
    batch, heads, seq, width = query.shape
    if not MIN_SEQUENCE <= seq <= MAX_SEQUENCE:
        return "sequence"
    if (batch, heads, width) != (1, _HEADS, _HEAD_DIM) or key.shape != value.shape or key.shape != (
        batch, _KV_HEADS, seq, width
    ):
        return "shape"
    if not query.dtype == key.dtype == value.dtype == torch.bfloat16:
        return "dtype"
    if query.device.type != "npu" or not query.device == key.device == value.device:
        return "device"
    return None


def _prefix_attention(q, k, v, mask):
    """Compute independent right-aligned query blocks and reassemble the softmax statistics."""
    # torch_npu is optional for users of the reference SDPA path.
    torch_npu = import_module("torch_npu")

    def _tile(start, end):
        # Right alignment makes query 0 of this tile see keys 0..start.
        # All keys at or beyond end can be omitted altogether.
        result, high, denom, *_ = torch_npu.npu_fusion_attention(
            q[:, start:end],
            k[:, :end],
            v[:, :end],
            _HEADS,
            "BSND",
            atten_mask=mask,
            scale=_SCALE,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=0,
            sparse_mode=3,
        )
        if (
            high.shape != (q.size(0), _HEADS, end - start, 8)
            or denom.shape != high.shape
            or high.dtype != torch.float32
            or denom.dtype != high.dtype
        ):
            raise RuntimeError("Unexpected softmax statistics from NPU fusion attention")
        return result, high, denom

    if q.size(1) <= _QUERY_TILE:
        return _tile(0, q.size(1))
    out = torch.empty_like(q)
    maximum = torch.empty((q.size(0), _HEADS, q.size(1), 8), device=q.device, dtype=torch.float32)
    total = torch.empty_like(maximum)
    for start, end in _prefixes(q.size(1)):
        result, high, denom = _tile(start, end)
        out[:, start:end].copy_(result)
        maximum[:, :, start:end].copy_(high)
        total[:, :, start:end].copy_(denom)
        del result, high, denom
    return out, maximum, total


@dataclass(eq=False, frozen=True)
class CacheKey:
    """Identity of one replacement and its optional per-device retention budget."""

    limit_bytes: int | None


@dataclass(eq=False)
class _Entry:
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    versions: tuple[int, ...]
    size: int


# Only the HP checkpoint owns each entry. Weak references also account for
# partially replayed or abandoned checkpoints without pinning their graphs.
_LIVE: WeakSet[_Entry] = WeakSet()
_LOCK = Lock()
_CACHE = object()


def _retain(key, out, maximum, total):
    tensors = (out.detach(), maximum.detach(), total.detach())
    size = sum(t.numel() * t.element_size() for t in tensors)
    limit = key.limit_bytes if isinstance(key, CacheKey) else None
    entry = _Entry(tensors, tuple(t._version for t in tensors), size)
    with _LOCK:
        if limit is not None:
            used = sum(item.size for item in _LIVE if item.tensors[0].device == out.device)
            if used + size > limit:
                return None
        _LIVE.add(entry)
    return entry


def _replay(entries, signature):
    if not entries:
        raise RuntimeError("GQA replay has no matching attention result in this checkpoint")
    expected, entry, reason = entries.popleft()
    if signature != expected:
        raise RuntimeError("GQA replay shape, dtype or device changed")
    if entry is None:
        return None, reason
    if any(t._version != version for t, version in zip(entry.tensors, entry.versions, strict=True)):
        raise RuntimeError("Cached GQA output or softmax statistics were modified before checkpoint replay")
    if has_dispatch_mode():
        return None, "dispatch_mode"
    if not all(has_dense_storage(t) for t in entry.tensors):
        return None, "storage"
    return entry.tensors, None


def _attention_values(q, k, v, mask, cache_key):
    """Reuse only the dropout-free FA result, never Q/K/V or the old autograd graph."""
    state = get_recompute_state() if cache_key is not None else None
    if state is None:
        record("fa_cache", "disabled" if cache_key is None else "no_checkpoint")
        return _prefix_attention(q, k, v, mask)
    # An inner non-reentrant checkpoint is transparent during a reentrant
    # no-grad forward but owns a separate FIFO during replay. Bypass both
    # sides of the outer frame before consuming or retaining any entries.
    if current_frame() is not None:
        record("fa_cache", "reentrant")
        return _prefix_attention(q, k, v, mask)

    # HP releases all resources after replay. A retained graph may be
    # replayed again, when there is no longer a cache for this invocation.
    cache = state.get_resource(_CACHE, lambda: None if state.is_recomputing else defaultdict(deque))
    if cache is None:
        record("fa_cache", "released")
        return _prefix_attention(q, k, v, mask)
    entries = cache[cache_key]
    signature = (q.shape, q.dtype, q.device)
    if state.is_recomputing:
        tensors, reason = _replay(entries, signature)
        record("fa_cache", reason)
        return tensors if tensors is not None else _prefix_attention(q, k, v, mask)

    out, maximum, total = _prefix_attention(q, k, v, mask)
    # An operator policy has its own FIFO. Skipping FA would leave its
    # first result queued for a later, possibly uncached, layer.
    if torch.is_inference_mode_enabled():
        # A frozen branch can run within the surrounding training checkpoint.
        # Inference tensors do not have a version counter.
        entries.append((signature, None, "inference"))
    elif has_dispatch_mode():
        entries.append((signature, None, "dispatch_mode"))
    else:
        entries.append((signature, _retain(cache_key, out, maximum, total), "budget"))
    return out, maximum, total


def _by_kv_head(x):
    """View [1, S, heads, D] as [S, KV heads, heads per group * D]."""
    return x.contiguous().view(x.size(1), _KV_HEADS, -1)


class _CausalAttention(torch.autograd.Function):
    """Run built-in CANN kernels. BSND output is the Transformers attention contract."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cache_key: object | None = None,
    ) -> torch.Tensor:
        """Crop future keys and preserve per-query statistics for one backward call.

        Args:
            ctx: Autograd context.
            query: Query heads in BNSD order.
            key: Shared key heads in BNSD order.
            value: Shared value heads in BNSD order.
            cache_key: Identity of this replacement when output caching is enabled.
        """
        q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        # CANN compressed causal mask. No sequence-by-sequence allocation.
        mask = torch.ones((2048, 2048), dtype=torch.bool, device=q.device).triu_(1)
        out, maximum, total = _attention_values(q, k, v, mask, cache_key)
        ctx.save_for_backward(q, k, v, out, maximum, total, mask)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Compute all input gradients with the native shared-head reduction.

        Args:
            ctx: Context with the original BSND inputs and concatenated statistics.
            grad: Upstream attention output derivative.
        """
        # Only imported after the NPU forward has succeeded.
        torch_npu = import_module("torch_npu")

        q, k, v, out, maximum, total, mask = ctx.saved_tensors
        # A separate backward per query tile would round each partial dK/dV to
        # BF16 before the reduction, changing even the first AdamW update.
        # Fold only the independent KV heads into batch. Each native reduction
        # still sees all eight queries per KV head and the full token sequence
        # in their original order. The ordinary kernel favors the BSND layout.
        grouped = torch.are_deterministic_algorithms_enabled()
        record("kv_group", None if grouped else "ordinary_mode")
        if grouped:
            # SBH folds the head groups into batch without transposing tokens.
            seq, width = q.size(1), q.size(3)
            q, k, v, grad, out = (_by_kv_head(t) for t in (q, k, v, grad, out))
            maximum = maximum.view(_KV_HEADS, _HEADS // _KV_HEADS, *maximum.shape[2:])
            total = total.view_as(maximum)
        dq, dk, dv, *_ = torch_npu.npu_fusion_attention_grad(
            q,
            k,
            v,
            grad.contiguous(),
            _HEADS // _KV_HEADS if grouped else _HEADS,
            "SBH" if grouped else "BSND",
            atten_mask=mask,
            softmax_max=maximum,
            softmax_sum=total,
            attention_in=out,
            scale_value=_SCALE,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=0,
            sparse_mode=2,
        )
        if grouped:
            dq, dk, dv = (t.reshape(1, seq, -1, width) for t in (dq, dk, dv))
        return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2), None


def causal_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Use prefix tiling for the supported Qwen training shape, retaining SDPA elsewhere.

    Args:
        module: Decoder attention instance.
        query: Query tensor in BNSD order.
        key: Key tensor in BNSD order.
        value: Value tensor in BNSD order.
        attention_mask: Explicit masks use the SDPA fallback.
        dropout: Attention dropout probability.
        scaling: Query scale from the model.
        is_causal: Optional override of the decoder's causal flag.
        **kwargs: Additional arguments for the original attention interface.

    Returns:
        BSND attention output and no materialized attention matrix.
    """
    causal = module.is_causal if is_causal is None else is_causal
    packed = any(kwargs.get(name) is not None for name in ("cu_seq_lens_q", "cu_seq_lens_k", "seq_idx"))
    if not module.training:
        reason = "inference"
    elif packed:
        reason = "packed"
    elif kwargs.get("output_attentions", False):
        reason = "output_attentions"
    else:
        reason = _fallback_reason(query, key, value, attention_mask, dropout, scaling, causal)
    record("gqa", reason)
    if reason is None:
        cache_key = getattr(module, "_hp_fa_cache_key", None)
        return _CausalAttention.apply(query, key, value, cache_key), None
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )
