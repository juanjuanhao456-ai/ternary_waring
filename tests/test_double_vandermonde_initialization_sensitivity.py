"""Initialization-sensitivity experiment for variable-projection pruning."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.variable_projection import (
    prune_support_with_variable_projection,
)


def _initialization_cases() -> list[tuple[str, list[float], list[float]]]:
    rng = np.random.default_rng(2026)
    random_b = rng.uniform(-3, 3, 2).tolist()
    random_c = rng.uniform(-3, 3, 2).tolist()
    return [
        ("slight", [0.1, 0.8], [0.2, 1.8]),
        ("medium", [-0.5, 1.5], [0.5, 2.5]),
        ("large", [-2.0, 3.0], [-1.0, 4.0]),
        ("b_swap", [0.8, 0.1], [0.2, 1.8]),
        ("c_swap", [0.1, 0.8], [1.8, 0.2]),
        ("both_swap", [0.8, 0.1], [1.8, 0.2]),
        ("random", random_b, random_c),
        ("far", [5.0, -4.0], [6.0, -3.0]),
    ]


def test_eight_initializations_are_repeatable_and_diagnosable() -> None:
    target, _ = moments_from_parameters(3, [0, 1], [0, 2], [[1, 0], [0, 2]])
    outcomes = []

    for case, initial_b, initial_c in _initialization_cases():
        result = prune_support_with_variable_projection(
            3, initial_b, initial_c, target, residual_tol=1e-8
        )
        exact = result.support and len(result.support) == 2 and result.final_residual_norm < 1e-8
        outcomes.append((case, result, bool(exact)))

    assert len(outcomes) == 8
    assert sum(exact for _, _, exact in outcomes) == 5
    assert {case for case, _, exact in outcomes if not exact} == {
        "large",
        "random",
        "far",
    }
    for _, result, _ in outcomes:
        assert np.isfinite(result.initial_residual_norm)
        assert np.isfinite(result.final_residual_norm)
        assert result.Gamma.shape == (2, 2)
