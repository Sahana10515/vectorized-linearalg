"""Pure-Python baselines, used for comparison with NumPy."""
import math


def matmul(a, b):
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def pairwise_distances(x, y):
    return [[math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b))) for b in y] for a in x]


def standardize(x):
    """Zero mean, unit (population) variance per column."""
    n = len(x)
    cols = list(zip(*x))
    means = [sum(c) / n for c in cols]
    stds = [math.sqrt(sum((v - m) ** 2 for v in c) / n) or 1.0 for c, m in zip(cols, means)]
    return [[(v - m) / s for v, m, s in zip(row, means, stds)] for row in x]
