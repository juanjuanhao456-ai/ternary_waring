"""Tests for greedy variable-projection support elimination."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.variable_projection import (
    prune_support_with_variable_projection,
)
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)


def test_varpro_pruning_reduces_four_support_entries_to_two() -> None:
    gamma_true = np.array([[1, 0], [0, 2]], dtype=float)
    target, _ = moments_from_parameters(3, [0, 1], [0, 2], gamma_true)

    result = prune_support_with_variable_projection(
        3, [0.1, 0.8], [0.2, 1.8], target, residual_tol=1e-8
    )

    assert result.initial_residual_norm > 0
    assert result.final_residual_norm < 1e-8
    assert result.success
    assert len(result.support) == 2
    assert np.count_nonzero(result.Gamma) == 2
    assert [entry["support_size"] for entry in result.history] == [4, 3, 2]
    assert sum(bool(entry["accepted"]) for entry in result.history) == 2
    assert result.history[-1]["accepted"] is False


def test_pruned_state_reconstructs_target_moments() -> None:
    gamma_true = np.array([[1, 0], [0, 2]], dtype=float)
    target, _ = moments_from_parameters(3, [0, 1], [0, 2], gamma_true)
    result = prune_support_with_variable_projection(
        3, [0.1, 0.8], [0.2, 1.8], target
    )
    matrix, _, _ = build_double_vandermonde_matrix(3, result.b, result.c)

    reconstructed = matrix @ vectorize_gamma(result.Gamma)

    np.testing.assert_allclose(reconstructed, target, atol=1e-8)
