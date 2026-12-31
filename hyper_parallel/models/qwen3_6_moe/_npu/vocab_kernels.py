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
"""Fuse target extraction, ignored rows and the BF16 logit derivative."""

import triton
import triton.language as tl


@triton.jit
def _loss_and_grad(LOGP, GRAD, TARGET, SELECTED, ROWS, V: tl.constexpr, BLOCK: tl.constexpr, IGNORE: tl.constexpr):
    blocks = tl.cdiv(V, BLOCK)
    for tile in range(tl.program_id(0), ROWS * blocks, tl.num_programs(0)):
        row = tile // blocks
        col = tile % blocks * BLOCK + tl.arange(0, BLOCK)
        idx = tl.load(TARGET + row)
        live = idx != IGNORE
        logp = tl.load(LOGP + row * V + col, col < V, -float("inf"))
        grad = tl.exp(logp) - (col == idx).to(tl.float32)
        tl.store(GRAD + row * V + col, tl.where(live, grad, 0.0).to(tl.bfloat16), col < V)
        if tile % blocks == 0:
            # Even a masked load must never form an out-of-vocabulary address.
            label = tl.where(live & (idx >= 0) & (idx < V), idx, 0)
            target = tl.load(LOGP + row * V + label)
            tl.store(SELECTED + row, tl.where(live, target, 0.0))
