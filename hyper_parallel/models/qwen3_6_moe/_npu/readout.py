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
"""Compute the recurrent and local contributions in separate contractions.

The boundary between the score and the masked exponentiation is explicit.
A masked exp(g_i - g_j) can overflow even when all inputs are finite. Mask
both operands before multiplying, then narrow the scores once to BF16."""

import triton
import triton.language as tl


@triton.jit
def _product(X, W, Z, NT: tl.constexpr, KIND: tl.constexpr):
    # 0 Q @ K.T, 1 Q @ H, 2 A @ V. No arithmetic in the store path.
    for i in range(tl.program_id(0), NT, tl.num_programs(0)):
        if KIND == 2:
            a = tl.load(tl.make_block_ptr(X + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)))
        else:
            a = tl.load(tl.make_block_ptr(X + i * 8192, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)))
        if KIND == 0:
            b = tl.load(tl.make_block_ptr(W + i * 8192, (128, 64), (1, 128), (0, 0), (128, 64), (0, 1)))
        elif KIND == 1:
            b = tl.load(tl.make_block_ptr(W + i * 16384, (128, 128), (128, 1), (0, 0), (128, 128), (1, 0)))
        else:
            b = tl.load(tl.make_block_ptr(W + i * 8192, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)))
        out = tl.dot(a, b)
        if KIND == 0:
            tl.store(
                tl.make_block_ptr(Z + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)),
                out,
            )
        else:
            tl.store(
                tl.make_block_ptr(Z + i * 8192, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)),
                out,
            )


@triton.jit
def _prepare_scores(S, G, A, NT: tl.constexpr):
    j = tl.arange(0, 64)
    for i in range(tl.program_id(0), NT, tl.num_programs(0)):
        g = tl.load(G + i * 64 + j)
        mask = j[:, None] >= j[None, :]
        addr = i * 4096 + j[:, None] * 64 + j[None, :]
        logits = tl.load(S + addr)
        delta = tl.where(mask, g[:, None] - g[None, :], 0.0)
        valid = tl.where(mask, logits, 0.0)
        tl.store(A + addr, (valid * tl.exp(delta)).to(tl.bfloat16))


@triton.jit
def _combine(M, U, G, Y, SCALE, BASE, NT: tl.constexpr, BLOCKS: tl.constexpr):
    d = tl.arange(0, 128)
    for block in range(tl.program_id(0), NT * 4, tl.num_programs(0)):
        i = block // 4
        t = (block % 4) * 16 + tl.arange(0, 16)
        gate = tl.load(G + i * 64 + t)
        src = i * 8192 + t[:, None] * 128 + d[None, :]
        m = tl.load(M + src)
        u = tl.load(U + src)
        y = m * tl.exp(gate)[:, None] * SCALE + u * SCALE
        tile = BASE + i
        offset = tile % BLOCKS * 262144 + tile // BLOCKS * 128
        tl.store(Y + offset + t[:, None] * 4096 + d[None, :], y.to(tl.bfloat16))
