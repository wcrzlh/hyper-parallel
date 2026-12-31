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
"""Dense BF16 GDN for one variable-length sequence, 32 value heads and 64-token chunks.

Flatten heads only for independent 64-token tiles. The two recurrent kernels
always see 32 separate histories. The input/carry layouts here match the
Triton kernels in components.functional._triton.gated_delta_net.
"""

from functools import lru_cache

from typing import Any

import torch  # pylint: disable=forbidden-backend-import
from torch.nn import functional as F  # pylint: disable=forbidden-backend-import
from torch.autograd.function import once_differentiable  # pylint: disable=forbidden-backend-import

from hyper_parallel.components.functional import gated_delta_net as hp
from hyper_parallel.components.functional._triton.gated_delta_net.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from hyper_parallel.components.functional._triton.gated_delta_net.solve_tril import _TRITON_SLICE_AVAILABLE
from hyper_parallel.components.functional._triton.gated_delta_net.utils import get_vector_num
from hyper_parallel.components.functional._triton.gated_delta_net.wy_fast import recompute_w_u_fwd_kernel

from ..geometry import GDN_CHUNK, aligned_length, channel_tile, projection_splits, readout_heads, reverse_windows
from . import adjoint, inverse, projection, readout, reverse_state
from .conv_grad import filter_gradient
from .storage import check_storage, cube_count

_HEADS, _WIDTH, _CHUNK = 32, 128, GDN_CHUNK
_SCALE = _WIDTH**-0.5


class _CausalProjection(torch.autograd.Function):
    """Produce head-major Q, K, V without a separate transpose or repeat."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, kernel: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Project, filter and normalize QKV in head-major order.

        Args:
            ctx: Autograd context.
            x: Packed QKV features before causal convolution.
            kernel: Depthwise convolution weights.
        """
        length = x.size(1)
        seq = aligned_length(length)
        if (
            x.shape != (1, length, 8192)
            or kernel.shape != (8192, 1, 4)
            or x.dtype != torch.bfloat16
            or kernel.dtype != x.dtype
        ):
            raise ValueError("Expected BF16 dense QKV and a depthwise four-tap filter")
        weight = kernel[:, 0].t().contiguous()
        check_storage(x, weight)
        ctx.save_for_backward(x, weight)
        if seq != length:
            x = F.pad(x, (0, 0, 0, seq - length))
        outputs = tuple(x.new_empty(1, _HEADS, seq, _WIDTH) for _ in range(3))
        split = projection_splits(get_vector_num())
        for part, out in enumerate(outputs):
            grid = (split * (32 if part == 2 else 16),)
            projection._activation[grid](x, weight, x, out, seq, 8192, part, 16, 128, split, False)
            if seq != length:
                # A padded convolution still sees the last three real tokens.
                out[:, :, length:].zero_()
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct the cropped depthwise convolution adjoint.

        Args:
            ctx: Saved input features and transposed filter.
            *grads: Incoming Q, K and V gradients.
        """
        original, weight = ctx.saved_tensors
        check_storage(original, weight)
        length = original.size(1)
        seq = aligned_length(length)
        x = original if seq == length else F.pad(original, (0, 0, 0, seq - length))
        # The last three convolution outputs are discarded by the causal crop.
        grad = x.new_empty(1, seq + 3, 8192)
        vectors = get_vector_num()
        split = projection_splits(vectors)
        for part, source in enumerate(grads):
            dy = source.contiguous()
            check_storage(dy)
            grid = (split * (32 if part == 2 else 16),)
            projection._activation[grid](x, weight, dy, grad, seq, 8192, part, 16, 128, split, True)
        grad[:, length:].zero_()
        # Keep the original reduction length and channel-major Conv1D layout.
        # Even identical values in a token-contiguous dX can change rounding
        # in the weight-gradient GEMM of the preceding QKV projection.
        du = grad[:, : length + 3].transpose(1, 2).contiguous()
        tile = channel_tile(length)
        if tile is not None:
            return _channel_grads(original, weight, grad, du, tile, vectors)
        dw = filter_gradient(original, du)
        dx = x.new_empty(1, 8192, seq)
        projection._feature[(256,)](grad, weight, dx, seq, 8192, 128, 32, 1)
        if seq != length:
            dx = dx[:, :, :length].contiguous()
        return dx.transpose(1, 2), dw


def _channel_grads(original, weight, scratch, du, tile, vectors):
    """Use one read-only cotangent for both independent convolution derivatives."""
    length = original.size(1)
    # The transpose has consumed the entire private scratch allocation.
    # Wait for that copy before reusing the storage for dX on another stream.
    if scratch.data_ptr() == du.data_ptr():
        raise RuntimeError("Channel gradients require separate transposed storage")
    dx = scratch.view(-1)[: 8192 * length].view(1, 8192, length)
    caller = torch.npu.current_stream()
    worker = _producer(original.device.index)
    worker.wait_stream(caller)
    try:
        with torch.npu.stream(worker):
            projection._channel[(vectors,)](du, weight, dx, length, 8192, tile)
        dw = filter_gradient(original, du)
    finally:
        # The caller owns all allocations, including on failed launches.
        caller.wait_stream(worker)
    return dx.transpose(1, 2), dw


@torch.library.custom_op("hyper_parallel::gdn_packed_inverse", mutates_args=())
def _packed_inverse(k: torch.Tensor, g: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Expose the compact inverse as one selective checkpoint boundary."""
    seq = aligned_length(k.size(2))
    tiles = _HEADS * (seq // _CHUNK)
    if (
        k.shape != (1, _HEADS, seq, _WIDTH)
        or g.shape != k.shape[:3]
        or beta.shape != g.shape
        or k.dtype != torch.bfloat16
        or beta.dtype != k.dtype
        or g.dtype != torch.float32
    ):
        raise ValueError("Expected BF16 head-major K/beta and FP32 chunk prefixes")
    if not _TRITON_SLICE_AVAILABLE:
        raise RuntimeError("GDN requires Triton-Ascend extract_slice and insert_slice")
    check_storage(k, g, beta)
    cores = cube_count()
    raw = g.new_empty((*g.shape, _CHUNK))
    inverse._gram[(cores,)](k, g, beta, raw, tiles)
    diag = g.new_empty((g.numel(), 16))
    inverse._rowsolve[(2 * cores,)](raw, diag, tiles, 32)
    panel = g.new_empty((g.numel(), 32))
    inverse._assemble[(cores,)](raw, diag, panel, tiles * 2, 16)
    packed = k.new_empty((tiles, 2560))
    inverse._compact[(cores,)](raw, panel, packed, tiles)
    return packed


@_packed_inverse.register_fake
def _packed_shape(k, g, beta):
    del g, beta
    return k.new_empty((k.size(1) * (k.size(2) // _CHUNK), 2560))


def _prepare_state(k, v, prefix, beta, matrix):
    """Use HP's WY and state kernels directly on their native contiguous inputs."""
    seq = k.size(2)
    blocks = seq // _CHUNK
    w, u = torch.empty_like(k), torch.empty_like(v)
    recompute_w_u_fwd_kernel[(cube_count(),)](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=matrix,
        g=prefix,
        gk=None,
        cu_seqlens=None,
        chunk_indices=None,
        T_tmp=_HEADS * seq,
        B=1,
        H=1,
        K=_WIDTH,
        V=_WIDTH,
        NT=_HEADS * blocks,
        BT=_CHUNK,
        BK=_WIDTH,
        BV=_WIDTH,
    )
    history = k.new_empty(1, _HEADS, blocks, _WIDTH, _WIDTH)
    value = torch.empty_like(v)
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[(1, _HEADS)](
        k=k,
        v=u,
        w=w,
        v_new=value,
        g=prefix,
        gk=None,
        h=history,
        h0=None,
        ht=None,
        cu_seqlens=None,
        chunk_offsets=None,
        T=seq,
        H=_HEADS,
        K=_WIDTH,
        V=_WIDTH,
        BT=_CHUNK,
        BV=_WIDTH,
        NT=blocks,
    )
    return w, history, value


def _readout(q, k, value, history, prefix):
    """Batch independent heads into a bounded scratch buffer. Return token-major output."""
    cores = cube_count()
    seq = q.size(2)
    blocks = seq // _CHUNK
    group = readout_heads(blocks)
    count = group * blocks
    raw = prefix.new_empty(count, 64, 64)
    scores = q.new_empty(count, 64, 64)
    carried = prefix.new_empty(count, 64, 128)
    local = torch.empty_like(carried)
    out = q.new_empty((1, seq, _HEADS, _WIDTH))
    for head in range(0, _HEADS, group):
        # Each dot still spans exactly one chunk. Only the launch grid is shared.
        query, key, val, state, gate = (x[0, head : head + group] for x in (q, k, value, history, prefix))
        readout._product[(cores,)](query, key, raw, count, 0)
        readout._prepare_scores[(cores * 2,)](raw, gate, scores, count)
        readout._product[(cores,)](query, state, carried, count, 1)
        readout._product[(cores,)](scores, val, local, count, 2)
        readout._combine[(cores * 2,)](carried, local, gate, out, _SCALE, head * blocks, count, blocks)
    return out


@lru_cache(maxsize=None)
def _producer(device):
    with torch.npu.device(device):
        return torch.npu.Stream()


def _reverse_state(q, k, w, gate, dy, scales, ends):
    """Overlap the next dV window with this window's sequential dH recurrence."""
    seq = q.size(2)
    blocks = seq // _CHUNK
    window, span = min(blocks, 48), 16
    caller = torch.npu.current_stream()
    worker = _producer(q.device.index)
    slots = gate.new_empty(2, _HEADS, window, _WIDTH, _WIDTH)
    dh = q.new_empty(1, _HEADS, blocks, _WIDTH, _WIDTH)
    du = torch.empty_like(q)
    carry = gate.new_zeros((_HEADS, _WIDTH, _WIDTH))
    free = [None, None]
    worker.wait_stream(caller)
    try:
        for step, (block, size) in enumerate(reverse_windows(blocks, window)):
            pos = block * _CHUNK
            slot = step % 2
            scratch = slots[slot]
            if free[slot] is not None:
                worker.wait_event(free[slot])
            with torch.npu.stream(worker):
                reverse_state._local_value[(_HEADS * size // span,)](
                    q[:, :, pos:],
                    k[:, :, pos:],
                    dy[:, pos:],
                    gate[:, :, pos:],
                    scratch,
                    du[:, :, pos:],
                    _SCALE,
                    size,
                    span,
                    blocks,
                )
                ready = worker.record_event()
            caller.wait_event(ready)
            reverse_state._propagate[(_HEADS,)](
                scratch,
                k[:, :, pos:],
                w[:, :, pos:],
                du[:, :, pos:],
                scales[:, :, pos:],
                ends[block:],
                dh[:, :, block:],
                du[:, :, pos:],
                carry,
                size,
                _WIDTH,
                seq,
            )
            free[slot] = caller.record_event()
    finally:
        # All scratch belongs to the caller, including on a partial launch.
        caller.wait_stream(worker)
    return dh, du


def _state_grads(q, k, v, dy, h, dh, gate, du, scales, ends):
    dq, dk, dw = (torch.empty_like(q) for _ in range(3))
    dg = torch.empty_like(gate)
    blocks = q.size(2) // _CHUNK
    tiles = _HEADS * blocks
    score = q.new_empty((tiles, 64, 64))
    left, right = torch.empty_like(gate), torch.empty_like(gate)
    grid = (tiles // 64,)
    adjoint._query_grad[grid](q, k, v, dy, h, du, gate, dq, dw, dg, score, left, right, _SCALE, 64, blocks)
    adjoint._key_grad[grid](q, k, v, scales, ends, h, dh, score, left, right, dk, dg, 64)
    return dq, dk, dw, dg


def _wy_grads(k, v, gate, beta, matrix, dw, du, dk):
    """Overwrite only private buffers from the two immediately preceding stages."""
    storage = {x.untyped_storage().data_ptr() for x in (k, v, gate, beta, matrix)}
    for tensor in (dw, du, dk):
        if (
            tensor.requires_grad
            or tensor.shape != k.shape
            or tensor.storage_offset()
            or not tensor.is_contiguous()
            or tensor.untyped_storage().data_ptr() in storage
        ):
            raise ValueError("WY backward needs distinct private gradient buffers")
        storage.add(tensor.untyped_storage().data_ptr())
    db, dg = torch.empty_like(beta), torch.empty_like(gate)
    da = torch.empty_like(matrix)
    tiles = gate.numel() // _CHUNK
    terms = gate.new_empty((tiles, 128))
    grid = (tiles // 32,)
    adjoint._first_wy[grid](k, v, beta, gate, matrix, dw, du, dw, du, terms, da, 32)
    adjoint._last_wy[grid](k, beta, dw, dk, db, dg, terms, da, 32)
    return dk, du, db, dg


class _DeltaRule(torch.autograd.Function):
    """Save the actual forward intermediates, including across checkpoint replay."""

    @staticmethod
    @hp.input_guard
    @hp.autocast_custom_fwd
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the recurrent delta rule in blocks of 64 tokens.

        Args:
            ctx: Autograd context.
            q: Normalized queries.
            k: Normalized keys.
            v: Values, with one timeline per head.
            g: FP32 per-token log decay in sequence-major order.
            beta: Update gates in sequence-major order.
        """
        seq = aligned_length(q.size(2))
        tiles = _HEADS * (seq // _CHUNK)
        if (
            any(x.shape != (1, _HEADS, seq, _WIDTH) or x.dtype != torch.bfloat16 for x in (q, k, v))
            or g.shape != (1, seq, _HEADS)
            or g.dtype != torch.float32
            or beta.shape != g.shape
            or beta.dtype != q.dtype
        ):
            raise ValueError("Unexpected GDN projection or gate geometry")
        check_storage(q, k, v, g, beta)
        prefix = hp.chunk_local_cumsum(g, chunk_size=_CHUNK, head_first=False).transpose(1, 2).contiguous()
        b = beta.transpose(1, 2).contiguous()
        packed = _packed_inverse(k, prefix, b)
        # A selective checkpoint may supply this buffer from its own cache.
        if packed.shape != (tiles, 2560) or packed.dtype != k.dtype:
            raise ValueError("Unexpected packed inverse geometry")
        check_storage(packed)
        matrix = q.new_empty(*prefix.shape, _CHUNK)
        inverse._expand[(cube_count(),)](packed, matrix, tiles)
        del packed
        w, history, value = _prepare_state(k, v, prefix, b, matrix)
        out = _readout(q, k, value, history, prefix)
        ctx.save_for_backward(q, k, v, prefix, b, matrix, w, history, value)
        return out

    @staticmethod
    @once_differentiable
    @hp.input_guard
    @hp.autocast_custom_bwd
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Propagate the state, query, key and WY derivatives in source order.

        Args:
            ctx: Saved recurrence, projection and packed-solve results.
            dy: Sequence-major output gradient.
        """
        q, k, v, gate, beta, matrix, w, history, value = ctx.saved_tensors
        check_storage(q, k, v, gate, beta, matrix, w, history, value, dy)
        scales = torch.empty_like(gate)
        tiles = gate.numel() // _CHUNK
        ends = gate.new_empty(tiles, _CHUNK)
        reverse_state._decays[(cube_count() * 2,)](gate, scales, ends, tiles, _CHUNK)
        dh, du = _reverse_state(q, k, w, gate, dy, scales, ends)
        dq, dk, dw, dg = _state_grads(q, k, value, dy, history, dh, gate, du, scales, ends)
        del scales, ends, dh, dy, history, value, w, q
        dk, dv, db, correction = _wy_grads(k, v, gate, beta, matrix, dw, du, dk)
        dg.add_(correction)
        dg = hp.chunk_local_cumsum(dg.transpose(1, 2).contiguous(), chunk_size=_CHUNK, reverse=True, head_first=False)
        return dq, dk, dv, dg, db.transpose(1, 2).contiguous()


def delta_rule(x: torch.Tensor, weight: torch.Tensor, g: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Evaluate the dense recurrent rule from the unfiltered QKV projection.

    Args:
        x: Packed BF16 QKV projection.
        weight: Depthwise four-tap filter.
        g: Per-token FP32 log decay.
        beta: Per-token update gates.

    Returns:
        Token-major output before the gated RMSNorm.
    """
    length = x.size(1)
    if g.shape != (1, length, _HEADS) or beta.shape != g.shape:
        raise ValueError("GDN gates must match the original sequence")
    q, k, v = _CausalProjection.apply(x, weight)
    extra = q.size(2) - length
    if extra:
        # Zero log decay and zero update gates make the padded tail a no-op.
        g = F.pad(g, (0, 0, 0, extra))
        beta = F.pad(beta, (0, 0, 0, extra))
    out = _DeltaRule.apply(q, k, v, g, beta)
    return out[:, :length] if extra else out
