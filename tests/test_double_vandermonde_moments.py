"""Tests for normalized-coefficient to two-dimensional moment mapping."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.moments import (
    moment_indices,
    moments_from_parameters,
    polynomial_to_moment_vector,
)
from ternary_waring.multi_index import ternary_monomials
from ternary_waring.synthetic import generate_waring_polynomial


def test_moment_count_is_the_number_of_ternary_degree_d_monomials() -> None:
    for degree in range(6):
        assert len(moment_indices(degree)) == (degree + 1) * (degree + 2) // 2


def test_moment_indices_follow_canonical_full_monomial_order() -> None:
    degree = 3
    expected = tuple((alpha[1], alpha[2]) for alpha in ternary_monomials(degree))

    assert moment_indices(degree) == expected
    assert all(degree - j - k >= 0 for j, k in moment_indices(degree))


def test_polynomial_to_moment_vector_matches_normalized_vector() -> None:
    polynomial = generate_waring_polynomial(3, [2, -1], [(1, 2, 3), (1, -1, 2)])

    moments, indices = polynomial_to_moment_vector(polynomial)

    np.testing.assert_allclose(moments, np.asarray(polynomial.normalized_vector()))
    assert indices == moment_indices(polynomial.degree)


def test_moments_from_parameters_matches_explicit_d3_values() -> None:
    b = [1, 2]
    c = [3, 4]
    gamma = [[1, 2], [3, 4]]

    moments, indices = moments_from_parameters(3, b, c, gamma)

    expected = []
    for j, k in indices:
        expected.append(
            sum(gamma[p][q] * b[p] ** j * c[q] ** k for p in range(2) for q in range(2))
        )

    np.testing.assert_allclose(moments, expected)
