"""Tests for the fixed-Gamma b,c residual objective."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.bc_objective import (
    bc_objective,
    bc_residual,
)
from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters


DEGREE = 3
B_TRUE = [0, 1]
C_TRUE = [0, 2]
GAMMA = np.array([[1, 0], [0, 2]], dtype=float)
TARGET_MOMENTS, _ = moments_from_parameters(DEGREE, B_TRUE, C_TRUE, GAMMA)


def test_true_nodes_have_zero_residual_and_objective() -> None:
    residual = bc_residual(DEGREE, B_TRUE, C_TRUE, GAMMA, TARGET_MOMENTS)

    assert len(residual) == len(TARGET_MOMENTS)
    assert np.linalg.norm(residual) < 1e-12
    assert bc_objective(DEGREE, B_TRUE, C_TRUE, GAMMA, TARGET_MOMENTS) < 1e-24


def test_perturbing_a_node_increases_objective() -> None:
    perturbed = bc_objective(
        DEGREE, [0, 1.5], C_TRUE, GAMMA, TARGET_MOMENTS
    )

    assert perturbed > 1e-6


def test_objective_changes_continuously_under_small_node_perturbations() -> None:
    values = [
        bc_objective(DEGREE, [0, 1 + delta], C_TRUE, GAMMA, TARGET_MOMENTS)
        for delta in (0.0, 1e-3, 2e-3)
    ]

    assert values[0] == 0.0
    assert 0.0 < values[1] < values[2]
    assert values[2] - values[1] < 1e-3


def test_shape_and_moment_length_checks() -> None:
    try:
        bc_residual(DEGREE, B_TRUE, C_TRUE, np.ones((2, 3)), TARGET_MOMENTS)
    except ValueError as error:
        assert "Gamma shape" in str(error)
    else:
        raise AssertionError("Gamma shape mismatch should raise ValueError")

    try:
        bc_residual(DEGREE, B_TRUE, C_TRUE, GAMMA, TARGET_MOMENTS[:-1])
    except ValueError as error:
        assert "moment_vector" in str(error)
    else:
        raise AssertionError("moment length mismatch should raise ValueError")
