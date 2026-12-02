"""Polynomial-input tests for the public Double Vandermonde solver."""

import numpy as np
import pytest

from ternary_waring.double_vandermonde_sparse import (
    solve_double_vandermonde_polynomial,
)
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)
from ternary_waring.polynomial import TernaryHomogeneousPolynomial


# f = x^3 + 2 (x + y + 2 z)^3, stored as ordinary coefficients.
POLYNOMIAL = TernaryHomogeneousPolynomial(
    3,
    {
        (3, 0, 0): 3,
        (2, 1, 0): 6,
        (2, 0, 1): 12,
        (1, 2, 0): 6,
        (1, 1, 1): 24,
        (1, 0, 2): 24,
        (0, 3, 0): 2,
        (0, 2, 1): 12,
        (0, 1, 2): 24,
        (0, 0, 3): 16,
    },
)


@pytest.mark.parametrize(
    ("initial_b", "initial_c"),
    [
        ([0.1, 0.8], [0.2, 1.8]),
        ([5.0, -4.0], [6.0, -3.0]),
    ],
    ids=["slight", "far"],
)
def test_polynomial_solver_recovers_and_verifies_normalized_coefficients(
    initial_b: list[float], initial_c: list[float]
) -> None:
    result = solve_double_vandermonde_polynomial(
        POLYNOMIAL,
        initial_b,
        initial_c,
        residual_tol=1e-8,
        n_starts=8,
        seed=2026,
    )

    assert result.success
    assert result.nnz == 2
    assert result.residual_norm < 1e-8
    assert result.polynomial_residual is not None
    assert result.polynomial_residual < 1e-8
    assert result.reconstructed is not None

    matrix, _, _ = build_double_vandermonde_matrix(
        POLYNOMIAL.degree, result.b, result.c
    )
    normalized = np.asarray(POLYNOMIAL.normalized_vector())
    np.testing.assert_allclose(
        matrix @ vectorize_gamma(result.Gamma), normalized, atol=1e-8
    )
    np.testing.assert_allclose(
        result.reconstructed.normalized_vector(), normalized, atol=1e-8
    )
