"""Tests for fixed-node Gamma least-squares recovery."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.gamma_solver import (
    solve_gamma_least_squares,
)
from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)


def test_exact_d3_gamma_recovery() -> None:
    degree = 3
    b = [0, 1]
    c = [0, 2]
    gamma_true = np.array([[1, 0], [0, 2]], dtype=float)
    moments, _ = moments_from_parameters(degree, b, c, gamma_true)

    result = solve_gamma_least_squares(degree, b, c, moments)

    np.testing.assert_allclose(result.Gamma, gamma_true, atol=1e-12)
    assert result.Gamma.shape == (2, 2)
    assert result.success
    assert result.residual_norm < 1e-12


def test_gamma_solver_returns_rank_and_singular_values() -> None:
    moments, _ = moments_from_parameters(3, [0, 1], [0, 2], [[1, 0], [0, 2]])

    result = solve_gamma_least_squares(3, [0, 1], [0, 2], moments)

    matrix, _, _ = build_double_vandermonde_matrix(3, [0, 1], [0, 2])
    assert result.rank == matrix.shape[1]
    assert result.singular_values.shape == (matrix.shape[1],)
    assert np.isfinite(result.condition_number)
    assert result.condition_number >= 1.0


def test_recovered_gamma_reconstructs_the_moment_vector() -> None:
    degree = 3
    b = [0, 1]
    c = [0, 2]
    gamma_true = np.array([[1, 0], [0, 2]], dtype=float)
    moments, _ = moments_from_parameters(degree, b, c, gamma_true)
    result = solve_gamma_least_squares(degree, b, c, moments)
    matrix, _, _ = build_double_vandermonde_matrix(degree, b, c)

    reconstructed_moments = matrix @ vectorize_gamma(result.Gamma)
    residual = np.linalg.norm(reconstructed_moments - moments)

    assert residual < 1e-12
