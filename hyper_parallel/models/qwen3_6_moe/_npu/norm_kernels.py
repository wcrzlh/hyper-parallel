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
"""Qwen zero-centered RMSNorm and the gated GDN variant.

Preserve the conversion to BF16 on both sides of the gated weight product.
The non-gated variant keeps both the normalization and the offset in FP32."""

import triton
import triton.language as tl

from .projection import _dsilu


@triton.jit
def _norm_fwd(X, W, Z, Y, N, EPS, H: tl.constexpr, M: tl.constexpr, GATE: tl.constexpr, TAIL: tl.constexpr):
    cols = tl.arange(0, H)
    w = tl.load(W + cols).to(tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(N, M), tl.num_programs(0)):
        rows = tile * M + tl.arange(0, M)
        pos = rows[:, None] * H + cols[None, :]
        valid = rows[:, None] < N
        if TAIL:
            # Repeat the last valid source row in the unused lane. Its output
            # has a private destination and is sliced off before any reduction.
            src = tl.minimum(rows, N - 1)[:, None] * H + cols[None, :]
            x = tl.load(X + src).to(tl.float32)
        else:
            x = tl.load(X + pos, valid, 0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / H) + EPS)
        xn = x * inv[:, None]
        if not GATE:
            y = xn * (1.0 + w[None, :])
        else:
            z = tl.load(Z + pos, valid, 0.0).to(tl.float32)
            xn16 = xn.to(tl.bfloat16).to(tl.float32)
            v = (xn16 * w[None, :]).to(tl.bfloat16).to(tl.float32)
            y = v * (z * tl.sigmoid(z))
        if TAIL:
            tl.store(Y + pos, y.to(tl.bfloat16))
        else:
            tl.store(Y + pos, y.to(tl.bfloat16), valid)


@triton.jit
def _pow1(x):
    # On this CANN build PowBackward0 calls Pow(x,1.0). It cannot be
    # replaced by x, even for BF16 inputs widened to float32.
    return tl.where(x < 0.0, -1.0, 1.0) * tl.exp(tl.log(tl.abs(x)))


@triton.jit
def _norm_bwd(
    X,
    W,
    Z,
    DY,
    DX,
    DW,
    DZ,
    N,
    EPS,
    H: tl.constexpr,
    M: tl.constexpr,
    GATE: tl.constexpr,
    TAIL: tl.constexpr,
):
    cols = tl.arange(0, H)
    w = tl.load(W + cols).to(tl.float32)
    tiles = tl.cdiv(N, M) if TAIL else N // M
    for t in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row = t * M + tl.arange(0, M)
        pos = row[:, None] * H + cols[None, :]
        src = pos
        if TAIL:
            src = tl.minimum(row, N - 1)[:, None] * H + cols[None, :]
        x = tl.load(X + src).to(tl.float32)
        dy = tl.load(DY + src).to(tl.float32)
        r = tl.abs(tl.rsqrt(tl.sum(x * x, 1) * (1.0 / H) + EPS))
        xn = x * r[:, None]
        if GATE:
            z = tl.load(Z + pos).to(tl.float32)
            hat = xn.to(tl.bfloat16).to(tl.float32)
            a = (hat * w[None, :]).to(tl.bfloat16).to(tl.float32)
            sig = tl.sigmoid(z)
            da = (dy * (z * sig)).to(tl.bfloat16).to(tl.float32)
            dn = (da * w[None, :]).to(tl.bfloat16).to(tl.float32)
            tl.store(DW + pos, (da * hat).to(tl.bfloat16))
            tl.store(DZ + pos, _dsilu(z, sig, dy * a).to(tl.bfloat16))
        else:
            dn = dy * (1.0 + w[None, :])
            tl.store(DW + pos, dy * xn)
        dr = tl.sum(dn * x, 1)
        dv = (-0.5 * dr) * (r * r * r)
        dx = dn * r[:, None] + (dv * (1.0 / H))[:, None] * (2.0 * _pow1(x))
        tl.store(DX + pos, dx.to(tl.bfloat16))
