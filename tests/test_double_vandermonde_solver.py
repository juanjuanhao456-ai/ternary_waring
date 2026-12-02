"""Tests for the public Double Vandermonde sparse solver interface."""

import numpy as np
import pytest

from ternary_waring.double_vandermonde_sparse import (
    DoubleVandermondeSparseResult,
    solve_double_vandermonde_sparse,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
)
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)


@pytest.mark.parametrize(
    ("initial_b", "initial_c"),
    [
        ([0.1, 0.8], [0.2, 1.8]),
        ([5.0, -4.0], [6.0, -3.0]),
    ],
    ids=["slight", "far"],
)
def test_public_solver_recovers_sparse_d3_moments(
    initial_b: list[float], initial_c: list[float]
) -> None:
    target, _ = moments_from_parameters(3, [0, 1], [0, 2], [[1, 0], [0, 2]])

    result = solve_double_vandermonde_sparse(
        3,
        target,
        initial_b,
        initial_c,
        residual_tol=1e-8,
        n_starts=8,
        seed=2026,
    )

    assert isinstance(result, DoubleVandermondeSparseResult)
    assert result.success
    assert result.nnz == 2
    assert len(result.support) == 2
    assert result.residual_norm < 1e-8
    assert len(result.history) == 8
    assert 0 <= result.best_restart < 8

    matrix, _, _ = build_double_vandermonde_matrix(3, result.b, result.c)
    reconstructed = matrix @ vectorize_gamma(result.Gamma)
    assert np.linalg.norm(reconstructed - target) < 1e-8
