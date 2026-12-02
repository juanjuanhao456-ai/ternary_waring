"""Tests for exhaustive automatic Double Vandermonde grid search."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.mn_search as mn_search_module
from ternary_waring.double_vandermonde_sparse.mn_search import (
    DoubleVandermondeMNSearchResult,
    solve_double_vandermonde_auto_mn,
)
from ternary_waring.synthetic import generate_waring_polynomial


CASES = (
    (
        "shared_b",
        [(0, 0), (0, 2)],
        [1, 2],
        2,
        2,
        2,
    ),
    (
        "shared_c",
        [(0, 0), (1, 0)],
        [1, 2],
        2,
        2,
        2,
    ),
    (
        "l_shape",
        [(0, 0), (0, 2), (1, 2)],
        [1, 2, 3],
        2,
        2,
        3,
    ),
    (
        "fully_distinct",
        [(0, 0), (1, 2), (-1, 1)],
        [1, 2, 3],
        3,
        3,
        3,
    ),
)


def _mock_grid_result(
    m: int,
    n: int,
    *,
    success: bool,
    nnz: int = 1,
    residual: float = 1.0,
) -> SimpleNamespace:
    support = tuple(
        (index // n, index % n) for index in range(min(nnz, m * n))
    )
    return SimpleNamespace(
        success=success,
        b=np.arange(m, dtype=float),
        c=np.arange(n, dtype=float),
        Gamma=np.zeros((m, n), dtype=float),
        support=support,
        nnz=nnz,
        residual_norm=residual,
        best_restart=0,
        history=[],
        message="mock grid result",
        reconstructed=None,
        polynomial_residual=residual,
        best_initialization_index=0,
    )


@pytest.mark.parametrize(
    ("case", "points", "weights", "max_m", "max_n", "expected_nnz"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_auto_mn_search_finds_sparse_success(
    case: str,
    points: list[tuple[int, int]],
    weights: list[int],
    max_m: int,
    max_n: int,
    expected_nnz: int,
    capsys,
) -> None:
    poly = generate_waring_polynomial(
        3,
        weights=weights,
        factors=[(1, b, c) for b, c in points],
    )

    result = solve_double_vandermonde_auto_mn(
        poly,
        max_m=max_m,
        max_n=max_n,
        n_starts=8,
        seed=2026,
        residual_tol=1e-8,
    )

    assert isinstance(result, DoubleVandermondeMNSearchResult)
    assert result.success
    assert result.nnz == expected_nnz
    assert result.residual_norm < 1e-8
    assert result.polynomial_residual is not None
    assert result.polynomial_residual < 1e-8
    assert 1 <= result.selected_m <= max_m
    assert 1 <= result.selected_n <= max_n
    assert len(result.grid_history) == max_m * max_n
    assert sum(bool(record["selected"]) for record in result.grid_history) == 1

    expected_grids = {
        (m, n) for m in range(1, max_m + 1) for n in range(1, max_n + 1)
    }
    assert {(record["m"], record["n"]) for record in result.grid_history} == (
        expected_grids
    )
    for record in result.grid_history:
        assert np.isfinite(record["moment_residual"])
        assert record["polynomial_residual"] is not None
        assert np.isfinite(record["polynomial_residual"])

    history_by_grid = {
        (int(record["m"]), int(record["n"])): record
        for record in result.grid_history
    }

    if case == "shared_b":
        assert (result.selected_m, result.selected_n) == (1, 2)
        minimal_grid = history_by_grid[(1, 2)]
        larger_grid = history_by_grid[(2, 2)]
        assert minimal_grid["success"] is True
        assert larger_grid["success"] is True
        assert minimal_grid["nnz"] == larger_grid["nnz"] == 2
        assert minimal_grid["moment_residual"] < 1e-8
        assert larger_grid["moment_residual"] < 1e-8
        assert (1 * 2, 1 + 2) < (2 * 2, 2 + 2)
        assert minimal_grid["selected"] is True
        assert larger_grid["selected"] is False
    elif case == "shared_c":
        assert (result.selected_m, result.selected_n) == (2, 1)
        minimal_grid = history_by_grid[(2, 1)]
        larger_grid = history_by_grid[(2, 2)]
        assert minimal_grid["success"] is True
        assert larger_grid["success"] is True
        assert minimal_grid["nnz"] == larger_grid["nnz"] == 2
        assert minimal_grid["moment_residual"] < 1e-8
        assert larger_grid["moment_residual"] < 1e-8
        assert (2 * 1, 2 + 1) < (2 * 2, 2 + 2)
        assert minimal_grid["selected"] is True
        assert larger_grid["selected"] is False
    elif case == "l_shape":
        assert (result.selected_m, result.selected_n) == (2, 2)
        assert result.nnz == 3
        strictly_smaller_grids = [
            record
            for grid, record in history_by_grid.items()
            if grid != (2, 2)
        ]
        assert strictly_smaller_grids
        assert all(record["success"] is False for record in strictly_smaller_grids)
        assert history_by_grid[(2, 2)]["success"] is True
    elif case == "fully_distinct":
        assert (result.selected_m, result.selected_n) == (3, 3)
        assert result.nnz == 3
        successful_grids = {
            grid
            for grid, record in history_by_grid.items()
            if record["success"] is True
        }
        assert successful_grids == {(3, 3)}

    with capsys.disabled():
        print(
            case,
            "selected",
            (result.selected_m, result.selected_n),
            "nnz",
            result.nnz,
            "residual",
            f"{result.residual_norm:.12e}",
        )
        for record in result.grid_history:
            print(
                " ",
                (record["m"], record["n"]),
                "success",
                record["success"],
                "nnz",
                record["nnz"],
                "residual",
                f'{record["moment_residual"]:.12e}',
            )


def test_auto_mn_search_returns_diagnostic_when_all_grids_fail() -> None:
    poly = generate_waring_polynomial(
        3,
        weights=[1, 2, 3],
        factors=[(1, 0, 0), (1, 1, 2), (1, -1, 1)],
    )

    result = solve_double_vandermonde_auto_mn(
        poly,
        max_m=1,
        max_n=1,
        n_starts=8,
        seed=2026,
        residual_tol=1e-8,
    )

    assert not result.success
    assert (result.selected_m, result.selected_n) == (1, 1)
    assert len(result.grid_history) == 1
    assert result.grid_history[0]["selected"]
    assert "All 1 grids failed" in result.message


def test_guided_pruning_preserves_selection_and_structural_tie_break(
    monkeypatch,
) -> None:
    poly = generate_waring_polynomial(2, weights=[1], factors=[(1, 0, 0)])
    calls: list[tuple[int, int]] = []

    successful = {
        (2, 3): 1e-6,
        (3, 2): 1e-7,
        # This lower-residual grid is structurally worse and cannot win.
        (3, 3): 1e-12,
    }

    def fake_fixed_grid_solver(poly, m, n, **kwargs):
        del poly, kwargs
        calls.append((m, n))
        if (m, n) in successful:
            return _mock_grid_result(
                m,
                n,
                success=True,
                nnz=2,
                residual=successful[(m, n)],
            )
        return _mock_grid_result(m, n, success=False)

    monkeypatch.setattr(
        mn_search_module,
        "solve_double_vandermonde_polynomial_auto_init",
        fake_fixed_grid_solver,
    )

    exhaustive = solve_double_vandermonde_auto_mn(poly, 3, 3)
    exhaustive_calls = list(calls)
    calls.clear()
    guided = solve_double_vandermonde_auto_mn(
        poly,
        3,
        3,
        rank_lower_bound=2,
        catalecticant_guided_pruning=True,
    )
    guided_calls = list(calls)

    assert exhaustive_calls == [
        (m, n) for m in range(1, 4) for n in range(1, 4)
    ]
    assert (1, 1) not in guided_calls
    assert (3, 1) in guided_calls  # Structurally smaller after certified (2,3).
    assert (3, 2) in guided_calls  # Same structural key as certified (2,3).
    assert (3, 3) not in guided_calls  # Strictly worse structural key.
    assert (exhaustive.selected_m, exhaustive.selected_n) == (3, 2)
    assert (guided.selected_m, guided.selected_n) == (3, 2)
    assert guided.nnz == exhaustive.nnz == 2
    assert guided.residual_norm == exhaustive.residual_norm == 1e-7

    history = {
        (record["m"], record["n"]): record for record in guided.grid_history
    }
    assert len(history) == 9
    assert history[(1, 1)]["evaluated"] is False
    assert history[(1, 1)]["skip_reason"] == (
        "capacity_below_rank_lower_bound"
    )
    assert history[(3, 1)]["evaluated"] is True
    assert history[(3, 2)]["evaluated"] is True
    assert history[(3, 3)]["evaluated"] is False
    assert history[(3, 3)]["skip_reason"] == (
        "structurally_worse_than_certified_candidate"
    )
    assert history[(3, 2)]["selected"] is True


@pytest.mark.parametrize(
    ("rank_lower_bound", "guided_pruning"),
    ((4, False), (None, True)),
)
def test_guided_pruning_requires_both_the_flag_and_a_lower_bound(
    monkeypatch,
    rank_lower_bound: int | None,
    guided_pruning: bool,
) -> None:
    poly = generate_waring_polynomial(2, weights=[1], factors=[(1, 0, 0)])
    calls: list[tuple[int, int]] = []

    def fake_fixed_grid_solver(poly, m, n, **kwargs):
        del poly, kwargs
        calls.append((m, n))
        return _mock_grid_result(m, n, success=False)

    monkeypatch.setattr(
        mn_search_module,
        "solve_double_vandermonde_polynomial_auto_init",
        fake_fixed_grid_solver,
    )

    result = solve_double_vandermonde_auto_mn(
        poly,
        2,
        2,
        rank_lower_bound=rank_lower_bound,
        catalecticant_guided_pruning=guided_pruning,
    )

    assert calls == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert all(record["evaluated"] is True for record in result.grid_history)
    assert all(record["skip_reason"] is None for record in result.grid_history)


def test_adaptive_multistart_is_forwarded_without_changing_grid_selection(
    monkeypatch,
) -> None:
    poly = generate_waring_polynomial(2, weights=[1], factors=[(1, 0, 0)])
    calls: list[tuple[int, int, dict[str, object]]] = []
    outcomes = {
        (1, 1): (False, 1, 1.0),
        (1, 2): (True, 2, 1e-6),
        (2, 1): (True, 2, 1e-7),
        (2, 2): (True, 2, 1e-12),
    }

    def fake_fixed_grid_solver(poly, m, n, **kwargs):
        del poly
        calls.append((m, n, dict(kwargs)))
        success, nnz, residual = outcomes[(m, n)]
        return _mock_grid_result(
            m,
            n,
            success=success,
            nnz=nnz,
            residual=residual,
        )

    monkeypatch.setattr(
        mn_search_module,
        "solve_double_vandermonde_polynomial_auto_init",
        fake_fixed_grid_solver,
    )

    result = solve_double_vandermonde_auto_mn(
        poly,
        2,
        2,
        rank_lower_bound=2,
        adaptive_multistart=True,
    )

    assert [(m, n) for m, n, _ in calls] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    ]
    assert all(kwargs["rank_lower_bound"] == 2 for _, _, kwargs in calls)
    assert all(kwargs["adaptive_multistart"] is True for _, _, kwargs in calls)
    assert (result.selected_m, result.selected_n) == (2, 1)
    assert result.nnz == 2


def test_adaptive_multistart_defaults_to_disabled() -> None:
    signature = inspect.signature(solve_double_vandermonde_auto_mn)
    assert signature.parameters["adaptive_multistart"].default is False
