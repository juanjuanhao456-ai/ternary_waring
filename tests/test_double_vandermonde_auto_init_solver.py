"""Tests for automatic-node initialization of the public solver."""

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.solver as solver_module
from ternary_waring.double_vandermonde_sparse import (
    solve_double_vandermonde_polynomial_auto_init,
)
from ternary_waring.double_vandermonde_sparse.solver import (
    DoubleVandermondeSparseResult,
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


def test_auto_initialized_solver_recovers_reproducibly() -> None:
    first = solve_double_vandermonde_polynomial_auto_init(
        POLYNOMIAL, m=2, n=2, n_starts=8, seed=2026
    )
    second = solve_double_vandermonde_polynomial_auto_init(
        POLYNOMIAL, m=2, n=2, n_starts=8, seed=2026
    )

    for result in (first, second):
        assert result.success
        assert result.nnz == 2
        assert result.residual_norm < 1e-8
        assert result.polynomial_residual is not None
        assert result.polynomial_residual < 1e-8
        assert result.best_initialization_index is not None
        assert 0 <= result.best_initialization_index < 8
        assert result.best_restart == 0
        assert len(result.history) == 8

    assert first.best_initialization_index == second.best_initialization_index
    assert first.support == second.support
    np.testing.assert_allclose(first.b, second.b)
    np.testing.assert_allclose(first.c, second.c)
    np.testing.assert_allclose(first.Gamma, second.Gamma)
    assert first.residual_norm == second.residual_norm
    assert first.polynomial_residual == second.polynomial_residual


def _mock_initializations(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            np.asarray([float(index), float(index) + 0.25]),
            np.asarray([float(index), float(index) + 0.5]),
        )
        for index in range(count)
    ]


def _mock_candidate(
    index: int,
    *,
    success: bool,
    nnz: int,
    residual: float,
) -> DoubleVandermondeSparseResult:
    support = tuple((index // 2, index % 2) for index in range(nnz))
    return DoubleVandermondeSparseResult(
        success=success,
        b=np.asarray([float(index), float(index) + 0.25]),
        c=np.asarray([float(index), float(index) + 0.5]),
        Gamma=np.zeros((2, 2), dtype=float),
        support=support,
        nnz=nnz,
        residual_norm=residual,
        best_restart=0,
        history=[],
        message=f"candidate {index}",
        reconstructed=POLYNOMIAL,
        polynomial_residual=residual / 10,
    )


def _install_mock_auto_init_pipeline(monkeypatch, outcomes):
    generated = []
    executed = []

    def fake_generate(m, n, n_starts, seed, scale):
        generated.append((m, n, n_starts, seed, scale))
        return _mock_initializations(n_starts)

    def fake_polynomial_solver(poly, initial_b, initial_c, **kwargs):
        del poly, initial_c, kwargs
        index = int(initial_b[0])
        executed.append(index)
        return _mock_candidate(index, **outcomes[index])

    monkeypatch.setattr(solver_module, "generate_initial_bc", fake_generate)
    monkeypatch.setattr(
        solver_module,
        "solve_double_vandermonde_polynomial",
        fake_polynomial_solver,
    )
    return generated, executed


def test_adaptive_schedule_supports_non_power_of_two_counts() -> None:
    assert solver_module._adaptive_start_checkpoints(1) == (1,)
    assert solver_module._adaptive_start_checkpoints(5) == (1, 2, 4, 5)
    assert solver_module._adaptive_start_checkpoints(8) == (1, 2, 4, 8)


def test_adaptive_stops_only_at_certified_stage_boundary(monkeypatch) -> None:
    outcomes = {
        0: {"success": False, "nnz": 4, "residual": 1.0},
        1: {"success": True, "nnz": 3, "residual": 1e-10},
        2: {"success": True, "nnz": 2, "residual": 5e-9},
        3: {"success": True, "nnz": 2, "residual": 1e-10},
        **{
            index: {"success": True, "nnz": 2, "residual": 1e-12}
            for index in range(4, 8)
        },
    }
    generated, executed = _install_mock_auto_init_pipeline(
        monkeypatch, outcomes
    )

    result = solve_double_vandermonde_polynomial_auto_init(
        POLYNOMIAL,
        m=2,
        n=2,
        n_starts=8,
        seed=2026,
        rank_lower_bound=2,
        adaptive_multistart=True,
    )

    assert generated == [(2, 2, 8, 2026, 1.0)]
    assert executed == [0, 1, 2, 3]
    assert len(executed) == len(set(executed))
    assert result.best_initialization_index == 3
    assert result.requested_n_starts == 8
    assert result.executed_n_starts == 4
    assert result.adaptive_multistart is True
    assert result.early_stopped is True
    assert result.early_stop_stage == 4
    assert result.early_stop_reason == "certified_rank_lower_bound_reached"
    assert [entry["initialization_index"] for entry in result.history] == [
        0,
        1,
        2,
        3,
    ]


@pytest.mark.parametrize(
    "rank_lower_bound",
    (None, 2),
    ids=("missing-lower-bound", "success-above-lower-bound"),
)
def test_adaptive_runs_all_starts_without_a_certificate(
    monkeypatch, rank_lower_bound
) -> None:
    outcomes = {
        index: {"success": True, "nnz": 3, "residual": 1e-6 / (index + 1)}
        for index in range(5)
    }
    _, executed = _install_mock_auto_init_pipeline(monkeypatch, outcomes)

    result = solve_double_vandermonde_polynomial_auto_init(
        POLYNOMIAL,
        m=2,
        n=2,
        n_starts=5,
        rank_lower_bound=rank_lower_bound,
        adaptive_multistart=True,
    )

    assert executed == [0, 1, 2, 3, 4]
    assert result.best_initialization_index == 4
    assert result.executed_n_starts == result.requested_n_starts == 5
    assert len(result.history) == 5
    assert result.early_stopped is False
    assert result.early_stop_stage is None
    assert result.early_stop_reason is None


def test_default_and_full_adaptive_paths_match_when_all_starts_run(
    monkeypatch,
) -> None:
    outcomes = {
        index: {
            "success": index >= 2,
            "nnz": 3,
            "residual": 1e-5 / (index + 1),
        }
        for index in range(8)
    }
    _, executed = _install_mock_auto_init_pipeline(monkeypatch, outcomes)

    exhaustive = solve_double_vandermonde_polynomial_auto_init(
        POLYNOMIAL, m=2, n=2, n_starts=8
    )
    adaptive = solve_double_vandermonde_polynomial_auto_init(
        POLYNOMIAL,
        m=2,
        n=2,
        n_starts=8,
        rank_lower_bound=None,
        adaptive_multistart=True,
    )

    assert executed == list(range(8)) + list(range(8))
    assert exhaustive.adaptive_multistart is False
    assert exhaustive.executed_n_starts == 8
    assert adaptive.executed_n_starts == 8
    assert adaptive.early_stopped is False
    assert exhaustive.best_initialization_index == adaptive.best_initialization_index
    assert exhaustive.success == adaptive.success
    assert exhaustive.nnz == adaptive.nnz
    assert exhaustive.residual_norm == adaptive.residual_norm
    assert exhaustive.support == adaptive.support
    assert exhaustive.history == adaptive.history
