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
"""BF16 Qwen RMSNorm and its gated GDN variant with FP32 reductions."""

from __future__ import annotations

import math
from typing import Any

import torch  # pylint: disable=forbidden-backend-import
from torch.autograd.function import once_differentiable  # pylint: disable=forbidden-backend-import

from .norm_kernels import _norm_bwd, _norm_fwd
from .storage import check_storage, cube_count


def _check_inputs(x, weight, gate, eps):
    width = x.size(-1)
    rows = x.numel() // width
    gated = gate is not None
    if (
        width not in ((128,) if gated else (256, 2048))
        or weight.shape != (width,)
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or (gated and (gate.shape != x.shape or gate.dtype != x.dtype))
        or not math.isfinite(eps)
        or eps <= 0
        or (width != 2048 and rows % (4096 // width))
        or not 0 < x.numel() < 2**31
    ):
        raise ValueError("Unsupported Qwen RMSNorm input")
    check_storage(x, weight, gate)
    return width, rows, gated


class _RMSNorm(torch.autograd.Function):
    """Fuse row-wise derivatives while preserving the original weight reduction."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor | None, eps: float) -> torch.Tensor:
        """Apply row-wise normalization with the appropriate weight convention.

        Args:
            ctx: Autograd context.
            x: Contiguous BF16 features.
            weight: Direct weight for gated GDN or offset for ordinary RMSNorm.
            gate: Optional GDN features before SiLU.
            eps: Positive variance offset.
        """
        width, rows, gated = _check_inputs(x, weight, gate, eps)
        # A one-row kernel changes the FP32 reduction order on Ascend. The
        # Q and gated inputs have 16 or 32 rows per token and are always whole.
        ctx.shape = x.shape
        ctx.tail = bool(rows % 2)
        ctx.save_for_backward(x, weight, gate)
        ctx.eps = eps
        # Only destination buffers need the extra lane. Never copy or read beyond X or dY.
        out = x.new_empty(rows + 1, width) if ctx.tail else torch.empty_like(x)
        _norm_fwd[(cube_count() * 4,)](
            x, weight, gate if gated else x, out, rows, eps, width, 4096 // width, gated, ctx.tail
        )
        return out[:-1].view(ctx.shape) if ctx.tail else out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        """Evaluate input derivatives and reduce the affine gradient.

        Args:
            ctx: Features and normalization parameters saved during forward.
            dy: Upstream derivative.
        """
        x, weight, gate = ctx.saved_tensors
        width = x.size(-1)
        gated = gate is not None
        dy = dy.contiguous()
        # Offload hooks can change the backing allocation after forward.
        check_storage(x, weight, gate, dy)
        dx = x.new_empty(x.numel() // width + 1, width) if ctx.tail else torch.empty_like(x)
        dz = torch.empty_like(gate) if gated else None
        partial = torch.empty_like(dx, dtype=x.dtype if gated else torch.float32)
        _norm_bwd[(cube_count() * 4,)](
            x,
            weight,
            gate if gated else x,
            dy,
            dx,
            partial,
            dz if gated else dx,
            x.numel() // width,
            ctx.eps,
            width,
            max(2, 2048 // width),
            gated,
            ctx.tail,
        )
        # Drop the dummy row before the sum-to-size reduction, retaining its
        # original axes and length even for a multi-sample input.
        if ctx.tail:
            dx = dx[:-1].view(ctx.shape)
            partial = partial[:-1].view(ctx.shape)
        dw = partial.sum(tuple(range(partial.ndim - 1))).to(weight.dtype)
        return dx, dw, dz, None


def normalize(x: torch.Tensor, weight: torch.Tensor, eps: float, gate: torch.Tensor | None = None) -> torch.Tensor:
    """Normalize hidden states, strided Q heads or the output of the GDN recurrence.

    Args:
        x: Input whose last dimension is normalized.
        weight: Learned one-dimensional parameter.
        eps: Variance offset.
        gate: Optional SiLU gate for GDN.
    """
    return _RMSNorm.apply(x.contiguous(), weight, gate, eps)
