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
"""Dense training geometry shared by the dispatcher, kernels and probes."""

from __future__ import annotations

from collections.abc import Iterator
from math import gcd

MIN_SEQUENCE = 2048
MAX_SEQUENCE = 65536
GDN_CHUNK = 64


def aligned_length(length: int) -> int:
    """Align a single GDN sequence to two chunks for the 32-head adjoint.

    Args:
        length: Real sequence length before internal padding.

    Returns:
        The smallest supported integral number of pairs of chunks.
    """
    if not MIN_SEQUENCE <= length <= MAX_SEQUENCE:
        raise ValueError(f"Expected a sequence of {MIN_SEQUENCE} to {MAX_SEQUENCE} tokens")
    return length + (-length) % (2 * GDN_CHUNK)


def reverse_windows(blocks: int, window: int = 48) -> Iterator[tuple[int, int]]:
    """Visit every state block once, ending with a possibly shorter window at the start.

    Args:
        blocks: Chunks per head, including the causal tail padding.
        window: Maximum number of chunks staged in one producer buffer.

    Yields:
        The first block and number of blocks in each window, in reverse order.
    """
    if min(blocks, window) <= 0:
        raise ValueError("Expected positive block and window counts")
    for stop in range(blocks, 0, -window):
        size = min(stop, window)
        yield stop - size, size


def readout_heads(blocks: int) -> int:
    """Batch independent heads into at most 1,024 scratch tiles (88 MiB).

    Args:
        blocks: Number of 64-token chunks per head, including padding.

    Returns:
        A power of two dividing the 32 value heads. At 48K and 64K the
        original one-head scratch layout is retained.
    """
    if not 0 < blocks <= MAX_SEQUENCE // GDN_CHUNK:
        raise ValueError("Unsupported chunk count for the readout")
    capacity = min(32, (MAX_SEQUENCE // GDN_CHUNK) // blocks)
    return 1 << (capacity.bit_length() - 1)


def projection_splits(vector_cores: int) -> int:
    """Distribute each projection over a whole number of Vector waves.

    Args:
        vector_cores: Available Vector cores on this device.

    Returns:
        Sequence splits per head. Both 16-head Q/K and 32-head V launch
        whole waves without changing the order of any per-row reduction.
    """
    if vector_cores <= 0:
        raise ValueError("Expected a positive Vector core count")
    return vector_cores // gcd(16, vector_cores)


def channel_tile(length: int) -> int | None:
    """Select an exact, unmasked input-gradient tile for a real sequence.

    Args:
        length: Real length, before any internal padding.

    Returns:
        Width of a whole channel tile, or None to transpose padded tiles.
    """
    if not MIN_SEQUENCE <= length <= MAX_SEQUENCE:
        raise ValueError("Expected a supported GDN length")
    for size in (4096, 2048):
        if length % size == 0:
            return size
    return None
