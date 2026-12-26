import numpy as np
from scipy import linalg
from vlinalg import decompositions as dec

rng = np.random.default_rng(7)


def test_full_rank_reconstructs():
    a = rng.random((10, 6))
    np.testing.assert_allclose(dec.low_rank(a, 6), a)


def test_low_rank_error_matches_eckart_young():
    a = rng.random((20, 12))
    s = linalg.svdvals(a)
    err = np.linalg.norm(a - dec.low_rank(a, 4))
    np.testing.assert_allclose(err, np.sqrt((s[4:] ** 2).sum()))


def test_pca_svd_equals_pca_eig():
    x = rng.standard_normal((100, 5)) * [5, 4, 3, 2, 1]
    c1, v1 = dec.pca_svd(x, 3)
    c2, v2 = dec.pca_eig(x, 3)
    np.testing.assert_allclose(v1, v2)
    # eigenvectors are only defined up to sign
    np.testing.assert_allclose(np.abs(c1 @ c2.T), np.eye(3), atol=1e-8)


def test_power_iteration():
    m = rng.random((8, 8))
    a = m @ m.T
    lam, v = dec.power_iteration(a)
    np.testing.assert_allclose(lam, linalg.eigvalsh(a)[-1])
    np.testing.assert_allclose(a @ v, lam * v, atol=1e-5)
