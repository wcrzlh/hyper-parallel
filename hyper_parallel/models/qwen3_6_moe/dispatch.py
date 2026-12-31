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
"""Optional per-process or scoped counts for the Qwen3.6 training replacements."""

from __future__ import annotations

import atexit
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock, RLock
from typing import Any


class DispatchStats:
    """Count replacement decisions on the host without reading or retaining device tensors."""

    def __init__(self) -> None:
        """Start with no dispatch events."""
        self._counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._lock = Lock()

    def record(self, name: str, reason: str | None) -> None:
        """Count a fast path or its fallback.

        Args:
            name: Operation name.
            reason: Why the fast path was not used, or None on a hit.
        """
        with self._lock:
            self._counts[name][reason or "hit"] += 1

    def summary(self) -> dict[str, dict[str, Any]]:
        """Return JSON-compatible call counts, fractions and fallback reasons."""
        result = {}
        with self._lock:
            snapshot = {key: value.copy() for key, value in self._counts.items()}
        for name, counts in sorted(snapshot.items()):
            total = sum(counts.values())
            hits = counts["hit"]
            reasons = {key: count for key, count in sorted(counts.items()) if key != "hit"}
            result[name] = {"hits": hits, "calls": total, "hit_rate": hits / total, "fallbacks": reasons}
        return result


def _report(stats: DispatchStats) -> None:
    summary = stats.summary()
    if summary:
        data = {"rank": os.environ.get("RANK", "0"), "qwen36_dispatch": summary}
        print(json.dumps(data, sort_keys=True), file=sys.stderr)


_DEFAULT = DispatchStats() if os.environ.get("HP_QWEN36_DISPATCH") == "1" else None
if _DEFAULT is not None:
    atexit.register(_report, _DEFAULT)
# Autograd can enter checkpoint replay on a worker thread without carrying
# Python ContextVars. One process-wide scope also sees those backward calls.
_SCOPES = [None]
_COLLECT = RLock()


@contextmanager
def collect_dispatch() -> Iterator[DispatchStats]:
    """Collect process-wide decisions, including autograd worker calls.

    Scopes may nest on the calling thread. Use separate processes for
    independent simultaneous probes.

    Yields:
        The host-side counters for the caller.

    Raises:
        RuntimeError: Another thread has an open collection scope.
    """
    if not _COLLECT.acquire(blocking=False):
        raise RuntimeError("Another thread is already collecting Qwen3.6 dispatch statistics")
    try:
        stats = DispatchStats()
        _SCOPES.append(stats)
        try:
            yield stats
        finally:
            _SCOPES.pop()
    finally:
        _COLLECT.release()


def record(name: str, reason: str | None = None) -> None:
    """Record a decision only when requested.

    Args:
        name: Operation name.
        reason: Optional fallback reason.
    """
    stats = _SCOPES[-1]
    if stats is not None:
        stats.record(name, reason)
    if _DEFAULT is not None:
        _DEFAULT.record(name, reason)
