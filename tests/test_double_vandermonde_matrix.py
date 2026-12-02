"""Tests for the Double Vandermonde design matrix and Gamma ordering."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    column_index_to_pq,
    pq_to_column_index,
    unvectorize_gamma,
    vectorize_gamma,
)


def test_d3_matrix_shape_and_row_ordering() -> None:
    matrix, row_indices, column_indices = build_double_vandermonde_matrix(
        3, [0, 1], [0, 2]
    )

    assert matrix.shape == (10, 4)
    assert len(row_indices) == (3 + 1) * (3 + 2) // 2
    assert row_indices[0] == (0, 0)
    assert row_indices[-1] == (0, 3)
    assert column_indices == ((0, 0), (0, 1), (1, 0), (1, 1))


def test_column_index_helpers_use_row_major_order() -> None:
    expected = ((0, 0), (0, 1), (1, 0), (1, 1))

    assert tuple(column_index_to_pq(index, 2) for index in range(4)) == expected
    assert tuple(pq_to_column_index(p, q, 2) for p, q in expected) == (0, 1, 2, 3)


def test_vectorize_and_unvectorize_gamma_are_inverses() -> None:
    gamma = np.array([[1, 0], [0, 2]])

    vector = vectorize_gamma(gamma)
    restored = unvectorize_gamma(vector, 2, 2)

    np.testing.assert_array_equal(vector, np.array([1, 0, 0, 2]))
    np.testing.assert_array_equal(restored, gamma)


def test_every_matrix_entry_matches_definition() -> None:
    b = np.array([0, 1])
    c = np.array([0, 2])
    matrix, rows, columns = build_double_vandermonde_matrix(3, b, c)

    for row, (j, k) in enumerate(rows):
        for column, (p, q) in enumerate(columns):
            assert matrix[row, column] == b[p] ** j * c[q] ** k


def test_matrix_times_gamma_matches_direct_moments() -> None:
    degree = 3
    b = [0, 1]
    c = [0, 2]
    gamma = np.array([[1, 0], [0, 2]])
    matrix, row_indices, _ = build_double_vandermonde_matrix(degree, b, c)
    direct, direct_indices = moments_from_parameters(degree, b, c, gamma)

    residual = np.linalg.norm(matrix @ vectorize_gamma(gamma) - direct)

    assert row_indices == direct_indices
    assert residual < 1e-12


def test_matrix_preserves_numeric_result_dtype_policy() -> None:
    real_matrix, _, _ = build_double_vandermonde_matrix(
        2,
        np.array([0, 1], dtype=np.float32),
        np.array([0, 2], dtype=np.int16),
    )
    complex_matrix, _, _ = build_double_vandermonde_matrix(
        2,
        np.array([0, 1j], dtype=np.complex64),
        np.array([0, 2], dtype=np.float32),
    )

    assert real_matrix.dtype == np.result_type(np.float32, np.int16, np.float64)
    assert complex_matrix.dtype == np.result_type(
        np.complex64, np.float32, np.float64
    )
