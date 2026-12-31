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
"""Compute the inverse of a unit lower triangular matrix in 64-token blocks.

Keep the Gram matrix and both block joins in FP32. Store just the ten
lower 16 x 16 tiles in BF16, including the four diagonal tiles.
The layout of one packed tile is two triangles followed by the lower left
32 x 32 block. Reconstruction is lossless for the dense BF16 inverse."""

import triton
import triton.language as tl


@triton.jit
def _gram(K, G, BETA, A, NT):
    r = tl.arange(0, 64)
    keep = r[:, None] > r[None, :]
    for i in range(tl.program_id(0), NT, tl.num_programs(0)):
        k = tl.load(tl.make_block_ptr(K + i * 8192, (64, 128), (128, 1), (0, 0), (64, 128), (1, 0)))
        g = tl.load(G + i * 64 + r)
        beta = tl.load(BETA + i * 64 + r)
        d = tl.dot(k, tl.trans(k))
        # HP clamps the *visible* gate difference to [-50, 50].
        d = tl.where(keep, d, 0.0)
        delta = tl.minimum(tl.maximum(g[:, None] - g[None, :], -50.0), 50.0)
        a = (d * tl.exp(delta)) * beta[:, None]
        tl.store(
            tl.make_block_ptr(A + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)),
            a,
        )


@triton.jit
def _rowsolve(
    RAW,
    DIAG,
    TILES: tl.constexpr,
    NB: tl.constexpr,
):
    ix = tl.arange(0, 16)
    cols = ix[None, :]
    idx = tl.arange(0, NB * 16)
    for group in range(tl.program_id(0), TILES * 4 // NB, tl.num_programs(0)):
        p = RAW + group * NB * 16 * 64
        raw = tl.zeros((NB, 16, 16), tl.float32)
        for blk in range(NB):
            src = tl.load(
                tl.make_block_ptr(
                    p,
                    (NB * 16, 64),
                    (64, 1),
                    (blk * 16, blk % 4 * 16),
                    (16, 16),
                    (1, 0),
                )
            )
            raw = tl.insert_slice(raw, src[None, :, :], (blk, 0, 0), (1, 16, 16), (1, 1, 1))
        orig = tl.reshape(tl.trans(raw, (1, 0, 2)), (16, NB * 16))
        x = tl.trans(-raw * (ix[:, None] > cols).to(tl.float32), (1, 0, 2))
        for i in range(1, 16):
            row = -tl.extract_slice(orig, (i, 0), (1, NB * 16), (1, 1))
            z = tl.reshape(row, (NB, 16))
            dot = tl.sum(tl.trans(z)[:, :, None] * x, 0)
            update = z + dot
            x = tl.insert_slice(x, update[None, :, :], (i, 0, 0), (1, NB, 16), (1, 1, 1))
        final = tl.trans(x, (1, 0, 2))
        ad = tl.where(ix[:, None] == cols, final + 1.0, final)
        tl.store(
            DIAG + (group * NB * 16 + idx[:, None]) * 16 + cols,
            tl.reshape(ad, (NB * 16, 16)),
        )


@triton.jit
def _assemble(
    RAW,
    DIAG,
    Y,
    TILES: tl.constexpr,
    H: tl.constexpr,
):
    for i in range(tl.program_id(0), TILES, tl.num_programs(0)):
        d = DIAG + i * (2 * H * H)
        a = RAW + i * 2 * H * 64 + i % (32 // H) * 2 * H
        x = tl.load(tl.make_block_ptr(d, (2 * H, H), (H, 1), (0, 0), (H, H), (1, 0)))
        z = tl.load(tl.make_block_ptr(d, (2 * H, H), (H, 1), (H, 0), (H, H), (1, 0)))
        b = tl.load(tl.make_block_ptr(a, (2 * H, 64), (64, 1), (H, 0), (H, H), (1, 0)))
        r = -tl.dot(tl.dot(z, b, input_precision="ieee"), x, input_precision="ieee")
        full = tl.zeros((2 * H, 2 * H), tl.float32)
        full = tl.insert_slice(full, x, (0, 0), (H, H), (1, 1))
        full = tl.insert_slice(full, z, (H, H), (H, H), (1, 1))
        full = tl.insert_slice(full, r, (H, 0), (H, H), (1, 1))
        value = full.to(Y.dtype.element_ty, fp_downcast_rounding="rtne")
        tl.store(
            tl.make_block_ptr(
                Y + i * 4 * H * H,
                (2 * H, 2 * H),
                (2 * H, 1),
                (0, 0),
                (2 * H, 2 * H),
                (1, 0),
            ),
            value,
        )


@triton.jit
def _save_part(D, X, W: tl.constexpr):
    tl.store(
        tl.make_block_ptr(D, (W, W), (W, 1), (0, 0), (W, W), (1, 0)),
        X.to(tl.bfloat16, fp_downcast_rounding="rtne"),
    )


@triton.jit
def _compact(RAW, PARTIAL, STORED, NT: tl.constexpr):
    for i in range(tl.program_id(0), NT, tl.num_programs(0)):
        d = PARTIAL + i * 2048
        x = tl.load(tl.make_block_ptr(d, (64, 32), (32, 1), (0, 0), (32, 32), (1, 0)))
        z = tl.load(tl.make_block_ptr(d, (64, 32), (32, 1), (32, 0), (32, 32), (1, 0)))
        b = tl.load(tl.make_block_ptr(RAW + i * 4096, (64, 64), (64, 1), (32, 0), (32, 32), (1, 0)))
        y = -tl.dot(tl.dot(z, b, input_precision="ieee"), x, input_precision="ieee")
        dest = STORED + i * 2560
        _save_part(dest, tl.extract_slice(x, (0, 0), (16, 16), (1, 1)), 16)
        _save_part(dest + 256, tl.extract_slice(x, (16, 0), (16, 16), (1, 1)), 16)
        _save_part(dest + 512, tl.extract_slice(x, (16, 16), (16, 16), (1, 1)), 16)
        _save_part(dest + 768, tl.extract_slice(z, (0, 0), (16, 16), (1, 1)), 16)
        _save_part(dest + 1024, tl.extract_slice(z, (16, 0), (16, 16), (1, 1)), 16)
        _save_part(dest + 1280, tl.extract_slice(z, (16, 16), (16, 16), (1, 1)), 16)
        _save_part(dest + 1536, y, 32)


@triton.jit
def _loadpart(X, W: tl.constexpr):
    return tl.load(tl.make_block_ptr(X, (W, W), (W, 1), (0, 0), (W, W), (1, 0)))


@triton.jit
def _triangle(X):
    z = tl.zeros((64, 64), tl.bfloat16)
    z = tl.insert_slice(z, _loadpart(X, 16), (0, 0), (16, 16), (1, 1))
    z = tl.insert_slice(z, _loadpart(X + 256, 16), (16, 0), (16, 16), (1, 1))
    z = tl.insert_slice(z, _loadpart(X + 512, 16), (16, 16), (16, 16), (1, 1))
    z = tl.insert_slice(z, _loadpart(X + 768, 16), (32, 32), (16, 16), (1, 1))
    z = tl.insert_slice(z, _loadpart(X + 1024, 16), (48, 32), (16, 16), (1, 1))
    z = tl.insert_slice(z, _loadpart(X + 1280, 16), (48, 48), (16, 16), (1, 1))
    return tl.insert_slice(z, _loadpart(X + 1536, 32), (32, 0), (32, 32), (1, 1))


@triton.jit
def _expand(STORED, FULL, NT: tl.constexpr):
    for i in range(tl.program_id(0), NT, tl.num_programs(0)):
        a = _triangle(STORED + i * 2560)
        tl.store(
            tl.make_block_ptr(FULL + i * 4096, (64, 64), (64, 1), (0, 0), (64, 64), (1, 0)),
            a,
        )
