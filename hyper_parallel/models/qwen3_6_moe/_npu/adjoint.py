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
"""Score, state and WY derivatives for dense head-major GDN.

Two 64-column products in a fixed order reproduce the reductions of the
reference. Keep the dS tile until dK has consumed it. Do not accumulate
the WY correction into the direct gradient before the BF16 boundary."""

import triton
import triton.language as tl


@triton.jit
def _part(X, j):
    return tl.load(tl.make_block_ptr(X, (64, 128), (128, 1), (0, 64 * j), (64, 64), (1, 0)))


@triton.jit
def _history(X, j):
    return tl.load(tl.make_block_ptr(X, (128, 128), (1, 128), (64 * j, 0), (64, 128), (0, 1)))


@triton.jit
def _dense(X):
    return tl.load(tl.make_block_ptr(X, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)))


@triton.jit
def _write(X, value):
    tl.store(
        tl.make_block_ptr(X, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)),
        value.to(tl.bfloat16),
    )


@triton.jit
def _query_grad(
    Q,
    K,
    V,
    DO,
    H,
    DV,
    G,
    DQ,
    DW,
    DG,
    S,
    L,
    R,
    SCALE,
    SPAN: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    t = tl.arange(0, 64)
    for j in range(SPAN):
        i = tl.program_id(0) * SPAN + j
        pos = i * 8192
        off = i * 16384
        g = tl.load(G + i * 64 + t)
        addr = i % BLOCKS * 64 * 4096 + i // BLOCKS * 128
        o0 = tl.load(tl.make_block_ptr(DO + addr, (64, 128), (4096, 1), (0, 0), (64, 64), (1, 0)))
        o1 = tl.load(tl.make_block_ptr(DO + addr, (64, 128), (4096, 1), (0, 64), (64, 64), (1, 0)))
        a = _history(H + off, 0)
        x = tl.dot(o0, a)
        dw = tl.dot(_part(DV + pos, 0), a)
        b = _history(H + off, 1)
        x += tl.dot(o1, b)
        dw += tl.dot(_part(DV + pos, 1), b)
        _write(DW + pos, -dw.to(tl.bfloat16))
        ds = tl.dot(o0, tl.trans(_part(V + pos, 0)))
        ds += tl.dot(o1, tl.trans(_part(V + pos, 1)))
        q = _dense(Q + pos)
        k = _dense(K + pos)
        score = tl.dot(q, tl.trans(k))
        distance = tl.maximum(-60.0, tl.minimum(60.0, g[:, None] - g[None, :]))
        # Either dot may overflow on the excluded half of the tile. Select
        # on both inputs before multiplication, never rely on 0 * inf.
        keep = t[:, None] >= t[None, :]
        ds = tl.where(keep, ds, 0.0) * tl.exp(distance) * SCALE
        mixed = ds * tl.where(keep, score, 0.0)
        tl.store(L + i * 64 + t, tl.sum(mixed, 1))
        tl.store(R + i * 64 + t, tl.sum(mixed, 0))
        d = ds.to(tl.bfloat16)
        tl.store(
            tl.make_block_ptr(S + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)),
            d,
        )
        x = x * tl.exp(g)[:, None] * SCALE
        tl.store(DG + i * 64 + t, tl.sum(x * q, 1))
        _write(DQ + pos, x + tl.dot(d, k))


@triton.jit
def _key_grad(
    Q,
    K,
    V,
    E,
    TAIL,
    H,
    DH,
    S,
    L,
    R,
    DK,
    DG,
    SPAN: tl.constexpr,
):
    r = tl.arange(0, 64)
    for j in range(SPAN):
        i = tl.program_id(0) * SPAN + j
        at = i * 8192
        off = i * 16384
        gp = i * 64
        g = tl.load(E + gp + r)
        decay = tl.load(TAIL + gp + r)
        a = _history(DH + off, 0)
        y = tl.dot(_part(V + at, 0), a)
        tail = tl.sum(_history(H + off, 0) * a)
        b = _history(DH + off, 1)
        y += tl.dot(_part(V + at, 1), b)
        tail += tl.sum(_history(H + off, 1) * b)
        tail = tail * decay
        k = _dense(K + at)
        y = y * g[:, None]
        dg = tl.load(DG + gp + r) - tl.sum(k * y, 1)
        tail += tl.sum(y * k)
        dg += tl.load(L + gp + r)
        dg -= tl.load(R + gp + r)
        tl.store(DG + gp + r, tl.where(r == 63, dg + tail, dg))
        s = tl.load(tl.make_block_ptr(S + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)))
        _write(DK + at, y + tl.dot(tl.trans(s), _dense(Q + at)))


@triton.jit
def _get_a(A):
    return tl.load(tl.make_block_ptr(A, (64, 64), (1, 64), (0, 0), (64, 64), (0, 1)))


@triton.jit
def _transform(DA, A, G):
    # The HP interface narrows twice, once before the first dot, then in between.
    t = tl.arange(0, 64)
    y = tl.dot(DA, A)
    z = tl.dot(A, y.to(tl.bfloat16))
    # WY only consumes the strict lower triangle, excluding the diagonal.
    keep = t[:, None] > t[None, :]
    delta = tl.where(keep, G[:, None] - G[None, :], 0.0)
    valid = tl.where(keep, -z, 0.0)
    return (valid * tl.exp(delta)).to(tl.bfloat16)


@triton.jit
def _first_wy(
    K,
    V,
    B,
    G,
    A,
    DW,
    DU,
    PRIMARY,
    DV,
    ACC,
    DA,
    SPAN: tl.constexpr,
):
    t = tl.arange(0, 64)
    for j in range(SPAN):
        i = tl.program_id(0) * SPAN + j
        pos = i * 8192
        beta = tl.load(B + i * 64 + t)
        g = tl.load(G + i * 64 + t)
        e = tl.exp(g)
        a = _get_a(A + i * 4096)
        k = _dense(K + pos)
        dw = _dense(DW + pos)
        x = tl.dot(a, dw)
        da = tl.dot(dw, tl.trans((k * beta[:, None] * e[:, None]).to(tl.bfloat16)))
        _write(PRIMARY + pos, x * beta[:, None] * e[:, None])
        product = x * k * e[:, None]
        db = tl.sum(product, 1)
        dg = tl.sum(product * beta[:, None], 1)
        v = _dense(V + pos)
        u = _dense(DU + pos)
        y = tl.dot(a, u)
        da += tl.dot(u, tl.trans((v * beta[:, None]).to(tl.bfloat16)))
        db += tl.sum(y * v, 1)
        _write(DV + pos, y * beta[:, None])
        tl.store(ACC + i * 128 + t, db)
        tl.store(ACC + i * 128 + 64 + t, dg)
        compact = tl.where(t[:, None] > t[None, :], da, 0.0).to(tl.bfloat16)
        compact = _transform(compact, a, g)
        tl.store(
            tl.make_block_ptr(DA + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)),
            compact,
        )


@triton.jit
def _last_wy(
    K,
    B,
    PRIMARY,
    DK,
    DB,
    DG,
    ACC,
    DA,
    SPAN: tl.constexpr,
):
    t = tl.arange(0, 64)
    for j in range(SPAN):
        i = tl.program_id(0) * SPAN + j
        pos = i * 8192
        beta = tl.load(B + i * 64 + t)
        k = _dense(K + pos)
        kb = (k * beta[:, None]).to(tl.bfloat16)
        gram = tl.dot(kb, tl.trans(k))
        da = tl.load(tl.make_block_ptr(DA + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)))
        grad = tl.dot(da, k)
        dkt = tl.dot(tl.trans(da), kb)
        dk = _dense(PRIMARY + pos) + dkt
        dk += grad * beta[:, None]
        _write(DK + pos, _dense(DK + pos) + dk.to(tl.bfloat16))
        mix = da * gram
        db = tl.load(ACC + i * 128 + t) + tl.sum(grad * k, 1)
        dg = tl.load(ACC + i * 128 + 64 + t) + (tl.sum(mix, 1) - tl.sum(mix, 0))
        tl.store(DG + i * 64 + t, dg)
        tl.store(DB + i * 64 + t, db.to(tl.bfloat16))
