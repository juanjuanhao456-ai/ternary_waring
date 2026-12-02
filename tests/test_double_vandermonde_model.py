"""Tests for the isolated Double Vandermonde problem data model."""

import numpy as np
import pytest

from ternary_waring.double_vandermonde_sparse.model import DoubleVandermondeProblem


def test_normal_initialization_converts_inputs_to_arrays() -> None:
    problem = DoubleVandermondeProblem(
        degree=4,
        b=[1, 2],
        c=np.array([3 + 1j, 4]),
        Gamma=[[1, 0], [2, 3]],
    )

    assert problem.degree == 4
    assert isinstance(problem.b, np.ndarray)
    assert isinstance(problem.c, np.ndarray)
    assert isinstance(problem.Gamma, np.ndarray)
    assert problem.Gamma.shape == (2, 2)


def test_m_and_n_are_node_counts() -> None:
    problem = DoubleVandermondeProblem(3, [1, 2, 3], [4, 5], np.zeros((3, 2)))

    assert problem.m == 3
    assert problem.n == 2


def test_gamma_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="Gamma shape"):
        DoubleVandermondeProblem(3, [1, 2], [4, 5, 6], np.zeros((2, 2)))


def test_repeated_b_and_c_are_reported() -> None:
    problem = DoubleVandermondeProblem(
        2, [1, 2, 1], [3, 4, 5, 4], np.zeros((3, 4))
    )

    assert problem.has_repeated_b
    assert problem.has_repeated_c


def test_support_mask_uses_strict_magnitude_threshold() -> None:
    problem = DoubleVandermondeProblem(
        2,
        [1, 2],
        [3, 4, 5],
        [[1.0, 1e-12, -2.0], [0.0, 1e-13, 1e-11]],
    )

    expected = np.array(
        [[True, False, True], [False, False, True]],
        dtype=bool,
    )
    np.testing.assert_array_equal(problem.support_mask(), expected)


def test_nnz_counts_nonzero_general_gamma_entries() -> None:
    problem = DoubleVandermondeProblem(
        2, [1, 2], [3, 4, 5], [[1.0, 1e-8, 0.0], [0.0, -2.0, 1e-13]]
    )

    assert problem.nnz() == 3
    assert problem.nnz(tol=1e-7) == 2
