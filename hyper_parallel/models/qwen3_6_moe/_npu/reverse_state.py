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
"""Pipelined local dV and reverse state recurrence.

A producer computes local dV and the FP32 contribution from dO for each
window. The sequential consumer carries dH backwards between windows. It
overwrites local dV with dU only after reading the corresponding tile."""

import triton
import triton.language as tl


@triton.jit
def _decays(
    G,
    F,
    TAIL,
    TILES: tl.constexpr,
    B: tl.constexpr,
):
    for start in range(tl.program_id(0), TILES // B, tl.num_programs(0)):
        row = start * B + tl.arange(0, B)
        col = tl.arange(0, 64)
        pos = row[:, None] * 64 + col[None, :]
        g = tl.load(G + pos)
        end = tl.load(G + row * 64 + 63)
        tl.store(F + pos, tl.exp(end[:, None] - g))
        tl.store(TAIL + pos, tl.broadcast_to(tl.exp(end)[:, None], (B, 64)))


@triton.jit
def _local_value(
    Q,
    K,
    DO,
    G,
    PRE,
    LOCAL,
    SCALE,
    N: tl.constexpr,
    SPAN: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    r = tl.arange(0, 64)
    for step in range(SPAN):
        i = tl.program_id(0) * SPAN + step
        tile = i // N * BLOCKS + i % N
        j = tile * 8192
        g = tl.load(G + tile * 64 + r)
        t = tl.load(tl.make_block_ptr(Q + j, (128, 64), (1, 128), (0, 0), (128, 64), (0, 1)))
        addr = tile % BLOCKS * 64 * 4096 + tile // BLOCKS * 128
        do = tl.load(tl.make_block_ptr(DO + addr, (64, 128), (4096, 1), (0, 0), (64, 128), (1, 0)))
        k = tl.load(tl.make_block_ptr(K + j, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)))
        s = tl.dot(k, t)
        mask = r[:, None] <= r[None, :]
        # Transposed causal mask. Preserve the HP multiplier order for dV.
        delta = tl.where(mask, g[None, :] - g[:, None], 0.0)
        valid = tl.where(mask, s, 0.0)
        a = (valid * tl.exp(delta) * SCALE).to(tl.bfloat16)
        dv = tl.dot(a, do)
        tl.store(
            tl.make_block_ptr(LOCAL + j, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)),
            dv.to(tl.bfloat16),
        )
        p = tl.dot(t * tl.exp(g)[None, :], do.to(tl.float32)) * SCALE
        tl.store(
            tl.make_block_ptr(PRE + i * 16384, (128, 128), (128, 1), (0, 0), (128, 128), (1, 0)),
            p,
        )


@triton.jit
def _propagate(
    PRE,
    K,
    W,
    DV,
    G,
    TAIL,
    DH,
    DU,
    CARRY,
    N: tl.constexpr,
    V: tl.constexpr,
    SEQ: tl.constexpr,
):
    head = tl.program_id(0) % 32
    col = tl.program_id(0) // 32 * V
    left = tl.make_block_ptr(CARRY + head * 16384, (128, 128), (128, 1), (0, col), (64, V), (1, 0))
    right = tl.make_block_ptr(CARRY + head * 16384, (128, 128), (128, 1), (64, col), (64, V), (1, 0))
    a = tl.load(left)
    b = tl.load(right)
    r = tl.arange(0, 64)
    for n in range(N - 1, -1, -1):
        base = n * 64
        off = (head * (SEQ // 64) + n) * 16384
        window_off = (head * N + n) * 16384
        tl.store(
            tl.make_block_ptr(DH + off, (128, 128), (128, 1), (0, col), (64, V), (1, 0)),
            a.to(tl.bfloat16),
        )
        tl.store(
            tl.make_block_ptr(DH + off, (128, 128), (128, 1), (64, col), (64, V), (1, 0)),
            b.to(tl.bfloat16),
        )
        decay = tl.load(TAIL + head * SEQ + base + r)[:, None]
        g = tl.load(G + head * SEQ + base + r)
        k0 = tl.load(tl.make_block_ptr(K + head * SEQ * 128, (SEQ, 128), (128, 1), (base, 0), (64, 64), (1, 0)))
        k1 = tl.load(tl.make_block_ptr(K + head * SEQ * 128, (SEQ, 128), (128, 1), (base, 64), (64, 64), (1, 0)))
        u = tl.dot(k0, a.to(tl.bfloat16)) + tl.dot(k1, b.to(tl.bfloat16))
        u = u * g[:, None] + tl.load(
            tl.make_block_ptr(
                DV + head * SEQ * 128,
                (SEQ, 128),
                (128, 1),
                (base, col),
                (64, V),
                (1, 0),
            )
        )
        ub = u.to(tl.bfloat16)
        tl.store(
            tl.make_block_ptr(
                DU + head * SEQ * 128,
                (SEQ, 128),
                (128, 1),
                (base, col),
                (64, V),
                (1, 0),
            ),
            ub,
        )
        x0 = tl.load(tl.make_block_ptr(PRE + window_off, (128, 128), (128, 1), (0, col), (64, V), (1, 0)))
        x1 = tl.load(tl.make_block_ptr(PRE + window_off, (128, 128), (128, 1), (64, col), (64, V), (1, 0)))
        w0 = tl.load(
            tl.make_block_ptr(
                W + head * SEQ * 128,
                (128, SEQ),
                (1, 128),
                (0, base),
                (64, 64),
                (0, 1),
            )
        )
        w1 = tl.load(
            tl.make_block_ptr(
                W + head * SEQ * 128,
                (128, SEQ),
                (1, 128),
                (64, base),
                (64, 64),
                (0, 1),
            )
        )
        a = a * decay + (x0 - tl.dot(w0, ub))
        b = b * decay + (x1 - tl.dot(w1, ub))

    tl.store(left, a)
    tl.store(right, b)
