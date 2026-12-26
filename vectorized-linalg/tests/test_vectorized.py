import numpy as np
import pytest
from vlinalg import pure, vectorized as vec

rng = np.random.default_rng(42)


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (5, 3, 4), (20, 30, 10)])
def test_matmul(m, k, n):
    a, b = rng.random((m, k)), rng.random((k, n))
    np.testing.assert_allclose(vec.matmul(a, b), pure.matmul(a.tolist(), b.tolist()))


@pytest.mark.parametrize("fn", [vec.pairwise_distances, vec.pairwise_distances_lowmem])
def test_pairwise(fn):
    x, y = rng.random((15, 4)), rng.random((9, 4))
    np.testing.assert_allclose(fn(x, y), pure.pairwise_distances(x.tolist(), y.tolist()))


def test_standardize_matches_pure_and_handles_constant_column():
    x = rng.random((30, 3))
    x[:, 1] = 5.0
    out = vec.standardize(x)
    np.testing.assert_allclose(out, pure.standardize(x.tolist()), atol=1e-12)
    assert np.all(out[:, 1] == 0)
