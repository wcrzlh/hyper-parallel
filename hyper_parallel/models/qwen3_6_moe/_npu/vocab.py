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
"""Precompute first-order CE gradients without a full FP32 vocabulary projection."""

from typing import Any

import torch  # pylint: disable=forbidden-backend-import
from torch.autograd.function import once_differentiable  # pylint: disable=forbidden-backend-import
from torch.nn import functional as F  # pylint: disable=forbidden-backend-import

from .storage import check_storage, cube_count, has_dispatch_mode
from .vocab_kernels import _loss_and_grad

_LOG_ROWS = 64
_BLOCK = 4096


def _tile(logits: torch.Tensor, grad: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Preserve HP log-softmax rounding and write derivatives to the caller's buffer."""
    rows, vocab = logits.shape
    selected = logits.new_empty(rows, dtype=torch.float32)
    indices = labels.int().contiguous()
    check_storage(logits, grad, indices, selected)
    cores = cube_count()
    for start in range(0, rows, _LOG_ROWS):
        batch = slice(start, start + _LOG_ROWS)
        local = logits[batch]
        # Repartition rows only. Reducing partial log sums across the vocabulary
        # changes BF16 gradients and amplifies errors in earlier decoder layers.
        logp = F.log_softmax(local, dim=-1, dtype=torch.float32)
        grid = (min(4 * cores, local.size(0) * ((vocab + _BLOCK - 1) // _BLOCK)),)
        _loss_and_grad[grid](
            logp, grad[batch], indices[batch], selected[batch], local.size(0), vocab, _BLOCK, ignore_index
        )
        del logp
    # Cross-entropy uses an NLL sum. A generic sum over the same rows can
    # select a different FP32 reduction tree. Each row already holds its
    # target log-probability (zero for ignored rows), so one column suffices.
    return F.nll_loss(selected[:, None], torch.zeros_like(labels), reduction="sum")


class ChunkLoss(torch.autograd.Function):
    """Use the same sequence chunks and BF16 weight accumulation order as ChunkedCausalLMLoss."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        """Return an unnormalized loss sum and save both first derivatives.

        Args:
            ctx: Autograd context.
            hidden: Final hidden states for one sample.
            weight: Shared vocabulary projection.
            labels: Aligned integer targets with ignored entries.
            chunk_size: Number of tokens per projection and weight update.
            ignore_index: Ignored target value.
        """
        # Validate once before narrowing to int32 or using a label as an address.
        valid = (labels == ignore_index) | ((labels >= 0) & (labels < weight.size(0)))
        if not bool(valid.all()):
            raise IndexError("CE target outside the vocabulary")
        dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
        dw = torch.zeros_like(weight, memory_format=torch.contiguous_format)
        loss = hidden.new_zeros((), dtype=torch.float32)
        # F.linear can be retained above ATen by a TorchFunctionMode or a
        # tensor subclass as well as by selective operator checkpointing.
        # Raw Triton stores bypass the saved tensor's version counter.
        private = not (has_dispatch_mode() or torch.overrides.has_torch_function((hidden, weight)))
        for start in range(0, hidden.size(1), chunk_size):
            slc = slice(start, start + chunk_size)
            inputs = hidden[:, slc].reshape(-1, hidden.size(-1))
            logits = F.linear(inputs, weight).contiguous()  # pylint: disable=not-callable
            grad = logits if private else torch.empty_like(logits)
            loss.add_(_tile(logits, grad, labels[:, slc].reshape(-1), ignore_index))
            del logits
            dh[:, slc].copy_((grad @ weight).view_as(hidden[:, slc]))
            dw.add_(grad.t() @ inputs)
            del grad
        ctx.save_for_backward(dh, dw)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        """Scale both precomputed derivatives by the outer objective.

        Args:
            ctx: Saved derivatives of the unnormalized sum.
            upstream: Scalar derivative, including any weighting of the MTP loss.
        """
        dh, dw = ctx.saved_tensors
        return dh * upstream, dw * upstream, None, None, None
