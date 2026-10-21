"""Process-parallel map for independent negotiations (each seed is self-contained,
so results are identical to a serial run)."""
import os
from multiprocessing import get_all_start_methods, get_context


def pmap(fn, items, processes=None, chunksize=4):
    processes = processes or max(1, os.cpu_count() or 1)
    items = list(items)
    if processes == 1 or len(items) < 2:
        return [fn(x) for x in items]
    method = "fork" if "fork" in get_all_start_methods() else "spawn"   # Windows has no fork
    if method == "spawn":
        # spawned workers re-import numpy; one BLAS thread each, or many workers exhaust memory
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with get_context(method).Pool(processes) as pool:
        return pool.map(fn, items, chunksize=chunksize)
