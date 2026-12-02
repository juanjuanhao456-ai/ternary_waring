"""Tests for residual-preserving greedy Gamma support pruning."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.gamma_solver import (
    solve_gamma_least_squares,
    solve_gamma_support_pruning,
)
from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)


def test_d3_pruning_recovers_two_term_gamma() -> None:
    degree = 3
    b = [0, 1]
    c = [0, 2]
    gamma_true = np.array([[1, 0], [0, 2]], dtype=float)
    moments, _ = moments_from_parameters(degree, b, c, gamma_true)
    initial = solve_gamma_least_squares(degree, b, c, moments)

    result = solve_gamma_support_pruning(
        degree, b, c, moments, residual_tol=1e-10
    )

    assert np.count_nonzero(initial.gamma) == 4
    assert result.nnz == 2
    np.testing.assert_allclose(result.Gamma, gamma_true, atol=1e-10)
    assert result.success
    assert result.residual_norm < 1e-10


def test_pruning_history_records_each_deletion_attempt() -> None:
    moments, _ = moments_from_parameters(3, [0, 1], [0, 2], [[1, 0], [0, 2]])

    result = solve_gamma_support_pruning(3, [0, 1], [0, 2], moments)

    assert result.history
    assert all(
        {
            "pq",
            "support_size_before",
            "refit_residual_norm",
            "accepted",
        }.issubset(entry)
        for entry in result.history
    )
    assert result.support_mask.shape == (2, 2)


def test_general_sparse_gamma_reconstructs_moments() -> None:
    degree = 3
    b = [0, 1]
    c = [0, 2, 3]
    gamma_sparse = np.array([[1, 0, 2], [0, 0, -3]], dtype=float)
    direct, _ = moments_from_parameters(degree, b, c, gamma_sparse)
    matrix, _, _ = build_double_vandermonde_matrix(degree, b, c)

    reconstructed = matrix @ vectorize_gamma(gamma_sparse)

    np.testing.assert_allclose(reconstructed, direct, atol=1e-12)
