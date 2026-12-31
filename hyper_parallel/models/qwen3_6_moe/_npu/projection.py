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
"""Causal depthwise convolution, SiLU, Q/K L2 normalization and layout conversion.

The Q and K heads are repeated in pairs. In backward, differentiate the two
copies separately before adding them. Reversing this order changes rounding."""

import triton
import triton.language as tl


@triton.jit
def _dsilu(x, sig, dy):
    # sig >= 0. Materialize the FP32 reciprocal before multiplying. This
    # prevents lowering sig*b as b/(1+exp(-x)), which changes BF16 rounding.
    s = tl.abs(sig)
    return dy * (s * (1.0 + x * (1.0 - s)))


@triton.jit
def _duplicate_dn(x, dy, inv):
    dot = tl.sum((x * dy).to(tl.bfloat16).to(tl.float32), 1).to(tl.bfloat16).to(tl.float32)
    ds = (-0.5 * (inv * inv * inv).to(tl.bfloat16).to(tl.float32) * dot).to(tl.bfloat16).to(tl.float32)
    cross = (x * ds[:, None]).to(tl.bfloat16).to(tl.float32)
    direct = (dy * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    return ((direct + cross).to(tl.bfloat16).to(tl.float32) + cross).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _activation(
    X,
    W,
    DY,
    OUT,
    S: tl.constexpr,
    C: tl.constexpr,
    PART: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    n = C // (2 if PART == 2 else 4) // D
    col = tl.program_id(0) % n
    off = tl.arange(0, D)
    ch = PART * (C // 4) + col * D + off
    w0 = tl.load(W + ch).to(tl.float32)
    w1 = tl.load(W + ch + C).to(tl.float32)
    w2 = tl.load(W + ch + 2 * C).to(tl.float32)
    w3 = tl.load(W + ch + 3 * C).to(tl.float32)
    for tile in range(tl.program_id(0) // n, S // T, SPLIT):
        rows = tile * T + tl.arange(0, T)
        pos = rows[:, None] * C + ch[None, :]
        if tile == 0:
            # Keep masked addresses inside the allocation on the first tile.
            p0 = tl.maximum(rows[:, None] - 3, 0) * C + ch[None, :]
            p1 = tl.maximum(rows[:, None] - 2, 0) * C + ch[None, :]
            p2 = tl.maximum(rows[:, None] - 1, 0) * C + ch[None, :]
            a = tl.load(X + p0, rows[:, None] >= 3, 0.0).to(tl.float32) * w0[None, :]
            a += tl.load(X + p1, rows[:, None] >= 2, 0.0).to(tl.float32) * w1[None, :]
            a += tl.load(X + p2, rows[:, None] >= 1, 0.0).to(tl.float32) * w2[None, :]
        else:
            a = tl.load(X + pos - 3 * C).to(tl.float32) * w0[None, :]
            a += tl.load(X + pos - 2 * C).to(tl.float32) * w1[None, :]
            a += tl.load(X + pos - C).to(tl.float32) * w2[None, :]
        a += tl.load(X + pos).to(tl.float32) * w3[None, :]
        u = a.to(tl.bfloat16).to(tl.float32)
        sig = tl.sigmoid(u)
        if PART != 2:
            z = (u * sig).to(tl.bfloat16).to(tl.float32)
            sq = (z * z).to(tl.bfloat16).to(tl.float32)
            ss = tl.sum(sq, 1).to(tl.bfloat16).to(tl.float32)
            d = (ss + 1.0e-6).to(tl.bfloat16).to(tl.float32)
            inv = tl.rsqrt(d).to(tl.bfloat16).to(tl.float32)
            addr = rows[:, None] * D + 2 * col * S * D + off[None, :]
            if BACKWARD:
                g0 = tl.load(DY + addr).to(tl.float32)
                g1 = tl.load(DY + addr + S * D).to(tl.float32)
                dz = (_duplicate_dn(z, g0, inv) + _duplicate_dn(z, g1, inv)).to(tl.bfloat16).to(tl.float32)
                tl.store(OUT + pos, _dsilu(u, sig, dz).to(tl.bfloat16))
            else:
                qk = (z * inv[:, None]).to(tl.bfloat16)
                tl.store(OUT + addr, qk)
                tl.store(OUT + addr + S * D, qk)
        elif BACKWARD:
            addr = rows[:, None] * D + col * S * D + off[None, :]
            dz = tl.load(DY + addr).to(tl.float32)
            tl.store(OUT + pos, _dsilu(u, sig, dz).to(tl.bfloat16))
        else:
            addr = rows[:, None] * D + col * S * D + off[None, :]
            tl.store(OUT + addr, (u * sig).to(tl.bfloat16))


@triton.jit
def _feature(
    DU,
    W,
    DX,
    S: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
):
    lane = tl.program_id(0) // (C // D)
    col = tl.program_id(0) % (C // D) * D + tl.arange(0, D)
    w0 = tl.load(W + col).to(tl.float32)
    w1 = tl.load(W + col + C).to(tl.float32)
    w2 = tl.load(W + col + 2 * C).to(tl.float32)
    w3 = tl.load(W + col + 3 * C).to(tl.float32)
    for t in range(lane, S // T, SPLIT):
        x = (t * T + tl.arange(0, T))[:, None] * C + col[None, :]
        a = tl.load(DU + x).to(tl.float32) * w3[None, :]
        a += tl.load(DU + x + C).to(tl.float32) * w2[None, :]
        a += tl.load(DU + x + 2 * C).to(tl.float32) * w1[None, :]
        a += tl.load(DU + x + 3 * C).to(tl.float32) * w0[None, :]
        # Match Conv1D backward's channel-major output. Transposing the
        # register tile avoids a separate full-sequence layout conversion.
        row = t * T + tl.arange(0, T)
        tl.store(DX + col[:, None] * S + row[None, :], tl.trans(a.to(tl.bfloat16)))


@triton.jit
def _channel(DU, W, DX, S: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
    # Reuse the contiguous [C, S + 3] cotangent already needed for dW.
    # S is the unpadded length. Each channel owns exactly three zero taps.
    tl.static_assert(S % T == 0)
    for ch in range(tl.program_id(0), C, tl.num_programs(0)):
        w0 = tl.load(W + ch).to(tl.float32)
        w1 = tl.load(W + ch + C).to(tl.float32)
        w2 = tl.load(W + ch + 2 * C).to(tl.float32)
        w3 = tl.load(W + ch + 3 * C).to(tl.float32)
        for j in range(S // T):
            row = j * T + tl.arange(0, T)
            p = ch * (S + 3) + row
            a = tl.load(DU + p).to(tl.float32) * w3
            a += tl.load(DU + p + 1).to(tl.float32) * w2
            a += tl.load(DU + p + 2).to(tl.float32) * w1
            a += tl.load(DU + p + 3).to(tl.float32) * w0
            tl.store(DX + ch * S + row, a.to(tl.bfloat16))
