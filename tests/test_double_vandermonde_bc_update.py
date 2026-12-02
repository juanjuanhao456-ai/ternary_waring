"""Tests for fixed-Gamma numerical b,c updates."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.bc_update import (
    update_bc_least_squares,
)
from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)


def test_fixed_gamma_update_reduces_d3_residual() -> None:
    degree = 3
    b_true = [0, 1]
    c_true = [0, 2]
    gamma = np.array([[1, 0], [0, 2]], dtype=float)
    target, _ = moments_from_parameters(degree, b_true, c_true, gamma)

    result = update_bc_least_squares(
        degree, [0.1, 0.8], [0.2, 1.8], gamma, target
    )

    assert result.final_residual_norm < result.initial_residual_norm
    assert result.final_residual_norm < 1e-10
    assert result.success
    assert result.nfev > 0
    assert result.message


def test_updated_nodes_reconstruct_target_moments() -> None:
    degree = 3
    gamma = np.array([[1, 0], [0, 2]], dtype=float)
    target, _ = moments_from_parameters(degree, [0, 1], [0, 2], gamma)
    result = update_bc_least_squares(
        degree, [0.1, 0.8], [0.2, 1.8], gamma, target
    )
    matrix, _, _ = build_double_vandermonde_matrix(degree, result.b, result.c)

    reconstructed = matrix @ vectorize_gamma(gamma)

    np.testing.assert_allclose(reconstructed, target, atol=1e-10)
