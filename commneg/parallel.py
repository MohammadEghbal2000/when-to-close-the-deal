"""Process-parallel map for independent negotiations (each seed is self-contained,
so results are identical to a serial run)."""
import os
from multiprocessing import get_context


def pmap(fn, items, processes=None, chunksize=4):
    processes = processes or max(1, os.cpu_count() or 1)
    items = list(items)
    if processes == 1 or len(items) < 2:
        return [fn(x) for x in items]
    with get_context("fork").Pool(processes) as pool:
        return pool.map(fn, items, chunksize=chunksize)
