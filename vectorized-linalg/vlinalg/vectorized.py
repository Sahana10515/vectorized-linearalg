"""Vectorized versions of the operations in pure.py."""
import numpy as np


def matmul(a, b):
    return np.asarray(a) @ np.asarray(b)


def pairwise_distances(x, y):
    """Broadcasting: (m, 1, d) - (1, n, d) -> (m, n, d). Uses O(m*n*d) memory."""
    x, y = np.asarray(x), np.asarray(y)
    diff = x[:, None, :] - y[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


def pairwise_distances_lowmem(x, y):
    """Uses |a-b|^2 = |a|^2 + |b|^2 - 2ab. O(m*n) memory, slightly less precise."""
    x, y = np.asarray(x), np.asarray(y)
    sq = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
    return np.sqrt(np.maximum(sq, 0))


def standardize(x):
    x = np.asarray(x, dtype=float)
    std = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(std == 0, 1.0, std)
