"""SVD and eigendecomposition applications."""
import numpy as np
from scipy import linalg


def low_rank(a, k):
    """Best rank-k approximation of a (Eckart-Young theorem)."""
    u, s, vt = linalg.svd(a, full_matrices=False)
    return (u[:, :k] * s[:k]) @ vt[:k]


def pca_svd(x, k):
    """Return (components, explained_variance) using SVD of centred data."""
    xc = x - x.mean(axis=0)
    _, s, vt = linalg.svd(xc, full_matrices=False)
    return vt[:k], s[:k] ** 2 / (len(x) - 1)


def pca_eig(x, k):
    """Same result via eigendecomposition of the covariance matrix."""
    vals, vecs = linalg.eigh(np.cov(x, rowvar=False))
    order = np.argsort(vals)[::-1][:k]
    return vecs[:, order].T, vals[order]


def power_iteration(a, iters=1000, tol=1e-12, seed=0):
    """Dominant eigenpair of a symmetric matrix."""
    v = np.random.default_rng(seed).standard_normal(a.shape[0])
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = a @ v
        norm = np.linalg.norm(w)
        if norm == 0:
            return 0.0, v
        v = w / norm
        new = v @ a @ v
        if abs(new - lam) < tol:
            return new, v
        lam = new
    return lam, v
