import tracemalloc
from functools import wraps
from time import perf_counter


def track_performance(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        counters = {"valid": 0, "invalid": 0}

        if tracemalloc.is_tracing():
            raise RuntimeError("Per-run peak measurement needs a fresh tracing session")

        tracemalloc.start()
        try:
            start = perf_counter()
            result = func(*args, **kwargs, counters=counters)
            elapsed = perf_counter() - start
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        metrics = {
            "candidates": counters["valid"] + counters["invalid"],
            **counters,
            "elapsed_seconds": elapsed,
            "peak_memory_kib": peak_bytes / 1024,
        }
        return result, metrics

    return wrapper
