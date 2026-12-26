"""Run: python -m benchmarks.run_benchmarks"""
import platform
import timeit
import tracemalloc
from pathlib import Path

import numpy as np
from vlinalg import pure, vectorized as vec

rng = np.random.default_rng(0)
OUT = Path(__file__).resolve().parent.parent / "results" / "benchmarks.md"


def best(fn):
    return min(timeit.repeat(fn, number=1, repeat=5))


def peak_mb(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def main():
    lines = [f"Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}", "",
             "## Speed (best of 5)", "",
             "| Operation | Size | Pure Python (ms) | NumPy (ms) | Speedup |", "|---|---|---|---|---|"]
    cases = []
    for n in (50, 100, 200):
        cases.append(("matmul", f"{n}x{n}", (rng.random((n, n)), rng.random((n, n)))))
    for n in (100, 500):
        cases.append(("pairwise_distances", f"{n}x{n}, d=8", (rng.random((n, 8)), rng.random((n, 8)))))
    for n in (1000, 10000):
        cases.append(("standardize", f"{n}x10", (rng.random((n, 10)),)))
    for name, size, args in cases:
        lists = [a.tolist() for a in args]
        p = best(lambda: getattr(pure, name)(*lists)) * 1000
        v = best(lambda: getattr(vec, name)(*args)) * 1000
        lines.append(f"| {name} | {size} | {p:.2f} | {v:.3f} | {p / v:.0f}x |")

    x, y = rng.random((1000, 32)), rng.random((1000, 32))
    lines += ["", "## Memory: pairwise distances, 1000x1000, d=32", "",
              "| Method | Peak (MB) | Time (ms) |", "|---|---|---|"]
    for fn in (vec.pairwise_distances, vec.pairwise_distances_lowmem):
        lines.append(f"| {fn.__name__} | {peak_mb(lambda: fn(x, y)):.0f} | {best(lambda: fn(x, y)) * 1000:.1f} |")

    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
