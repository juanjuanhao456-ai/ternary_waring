"""Multi-start sensitivity checks for variable-projection pruning."""

import numpy as np

from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.multistart import (
    solve_varpro_pruning_multistart,
)


def test_multistart_preserves_slight_success_and_records_eight_restarts() -> None:
    target, _ = moments_from_parameters(3, [0, 1], [0, 2], [[1, 0], [0, 2]])

    result = solve_varpro_pruning_multistart(
        3, [0.1, 0.8], [0.2, 1.8], target, n_starts=8, seed=2026
    )

    assert len(result.attempts) == 8
    assert result.success
    assert result.nnz == 2
    assert result.residual_norm < 1e-8
    assert 0 <= result.best_restart < 8


def test_multistart_runs_previous_failure_initializations() -> None:
    target, _ = moments_from_parameters(3, [0, 1], [0, 2], [[1, 0], [0, 2]])
    cases = {
        "large": ([-2.0, 3.0], [-1.0, 4.0]),
        "random": ([-1.926391117947383, 0.8394789942909275], [-0.19638959313908932, -0.776996837351712]),
        "far": ([5.0, -4.0], [6.0, -3.0]),
    }

    for initial_b, initial_c in cases.values():
        result = solve_varpro_pruning_multistart(
            3, initial_b, initial_c, target, n_starts=8, seed=2026
        )
        assert len(result.attempts) == 8
        assert np.isfinite(result.residual_norm)
        assert all(np.isfinite(attempt["final_residual"]) for attempt in result.attempts)
