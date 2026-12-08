import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from transform import matvec_loops, matvec_columns, matmul_loops, is_linear


rng = np.random.default_rng(0)


def test_d11_by_hand():
    assert matvec_loops([[2, 1], [0, 1]], [3, -2]) == [4, -2]


@pytest.mark.parametrize("m,n", [(2, 2), (3, 3), (3, 5), (7, 4)])
def test_matvec_matches_numpy(m, n):
    for _ in range(100):
        A, x = rng.standard_normal((m, n)), rng.standard_normal(n)
        assert np.allclose(matvec_loops(A.tolist(), x.tolist()), A @ x)
        assert np.allclose(matvec_columns(A.tolist(), x.tolist()), A @ x)


@pytest.mark.parametrize("m,n,p", [(2, 2, 2), (3, 4, 2), (5, 3, 6)])
def test_matmul_matches_numpy(m, n, p):
    for _ in range(100):
        A, B = rng.standard_normal((m, n)), rng.standard_normal((n, p))
        assert np.allclose(matmul_loops(A.tolist(), B.tolist()), A @ B)


def test_composition_is_associative_and_order_matters():
    R, Sh = [[0.0, -1], [1, 0]], [[1.1, 1], [0, 1]]
    x = [0.3, -1.7]

    assert np.allclose(
        matvec_loops(matmul_loops(R, Sh), x),
        matvec_loops(R, matvec_loops(Sh, x)),
    )
    assert not np.allclose(matmul_loops(R, Sh), matmul_loops(Sh, R))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        matvec_loops([[1, 2], [3, 4]], [1, 2, 3])

    with pytest.raises(ValueError):
        matmul_loops([[1, 2, 3]], [[1, 2]])


def test_is_linear():
    A = rng.standard_normal((3, 3))

    assert is_linear(lambda v: A @ v, 3)
    assert not is_linear(lambda v: A @ v + 1.0, 3)
    assert not is_linear(lambda v: v ** 2, 3)