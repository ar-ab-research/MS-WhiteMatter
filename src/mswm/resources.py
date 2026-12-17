"""How many subjects to process at once, given the machine's cores and memory.

A subject is processed by one worker process. How much memory a worker needs depends
on the step: segmenting on the CPU takes about 7 GB, the rest 2 to 3 GB. So instead of
a fixed number, a new subject only starts when there is room for it under the memory
limit, judged by the largest worker seen so far.
"""
from __future__ import annotations

import math
import os
import time

GB = 1024 ** 3
FIRST_GUESS = 3 * GB    # per worker, until a real one has been measured
SETTLING = 90           # seconds a new worker takes to reach its full size


def cpu_budget(max_cpu_pct: int) -> int:
    return max(1, math.floor((os.cpu_count() or 1) * max_cpu_pct / 100))


def worker_limit(workers: int | str, max_cpu_pct: int, n_subjects: int) -> int:
    """At most this many workers: the setting, or for auto the cores we may use."""
    wanted = cpu_budget(max_cpu_pct) if workers == "auto" else int(workers)
    return max(1, min(wanted, n_subjects))


class MemoryGate:
    """Says when another worker may start without going over the memory limit."""

    def __init__(self, max_memory_pct: int):
        import psutil

        self._psutil = psutil
        self.limit = psutil.virtual_memory().total * max_memory_pct / 100
        self.per_worker = FIRST_GUESS

    def _children_rss(self) -> list[int]:
        sizes = []
        for child in self._psutil.Process().children(recursive=True):
            try:
                sizes.append(child.memory_info().rss)
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                pass
        return sizes

    def update(self) -> None:
        sizes = self._children_rss()
        if sizes:
            self.per_worker = max(self.per_worker, max(sizes))

    def room_for_one(self, start_times: list[float]) -> bool:
        """start_times: when each subject still running was started."""
        now = time.time()
        # subjects that started a moment ago have not grown yet, so count them as full size
        settling = sum(1 for t in start_times if now - t < SETTLING)
        used = self._psutil.virtual_memory().used + self.per_worker * settling
        return used + self.per_worker <= self.limit

    def describe(self) -> str:
        return f"{self.limit / GB:.0f} GB memory limit, {self.per_worker / GB:.1f} GB per worker"
