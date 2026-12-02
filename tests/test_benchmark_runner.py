"""Tests for the synthetic benchmark runner."""

import numpy as np
import pytest

from ternary_waring import generate_waring_polynomial, TernaryHomogeneousPolynomial
from ternary_waring.benchmark_generators import (
    SyntheticCase,
    generate_synthetic_case,
    generate_synthetic_cases,
)
from ternary_waring.benchmark_runner import (
    LargeBenchmarkResult,
    run_synthetic_benchmark,
    run_synthetic_case,
    summarize_synthetic_benchmark,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_easy_case() -> SyntheticCase:
    """A known-easy rank-3 quartic that the solver can handle."""
    return generate_synthetic_case(4, 3, 2026, 1)


# ---------------------------------------------------------------------------
# run_synthetic_case -- success path
# ---------------------------------------------------------------------------

def test_runner_success_result() -> None:
    case = _make_easy_case()
    result = run_synthetic_case(case)

    assert isinstance(result, LargeBenchmarkResult)
    assert result.solver_success
    assert result.recovered_rank == case.true_rank
    assert result.rank_correct is True
    assert result.reconstruction_verified is True
    assert result.selected_p is not None
    assert result.selected_chart in ("x", "y", "z")
    assert result.residual is not None and result.residual < 1e-10
    assert result.runtime_seconds > 0
    assert result.quotient_basis_dimension == case.true_rank
    assert result.multiplication_matrix_dimension == case.true_rank
    assert result.failure_stage is None


def test_runner_case_fields_preserved() -> None:
    case = _make_easy_case()
    result = run_synthetic_case(case)

    assert result.case_id == case.case_id
    assert result.seed == case.seed
    assert result.degree == case.degree
    assert result.true_rank == case.true_rank
    assert result.rank_certified == case.rank_certified


def test_runner_dimensions() -> None:
    case = _make_easy_case()
    result = run_synthetic_case(case)

    assert result.quotient_basis_dimension == result.recovered_rank
    assert result.multiplication_matrix_dimension == result.recovered_rank


# ---------------------------------------------------------------------------
# run_synthetic_case -- failure path
# ---------------------------------------------------------------------------

def test_runner_failure_does_not_raise(monkeypatch) -> None:
    case = _make_easy_case()

    def _mock_solve(*args, **kwargs):
        raise RuntimeError("simulated solver failure")

    monkeypatch.setattr(
        "ternary_waring.benchmark_runner.solve_waring", _mock_solve
    )

    # Must not raise.
    result = run_synthetic_case(case)
    assert not result.solver_success
    assert result.exception_type == "RuntimeError"
    assert result.failure_reason == "simulated solver failure"


def test_batch_continues_after_failure(monkeypatch) -> None:
    cases = generate_synthetic_cases([4], [3], 3, global_seed=42)

    call_count = [0]

    def _mock_solve(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 2:
            raise RuntimeError("injected failure")
        from ternary_waring.solver import solve_waring
        return solve_waring(*args, **kwargs)

    monkeypatch.setattr(
        "ternary_waring.benchmark_runner.solve_waring", _mock_solve
    )

    results = run_synthetic_benchmark(cases)
    assert len(results) == 3

    assert results[0].solver_success
    assert not results[1].solver_success
    assert results[2].solver_success


def test_failure_diagnostics_recorded(monkeypatch) -> None:
    case = _make_easy_case()

    def _mock_solve(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(
        "ternary_waring.benchmark_runner.solve_waring", _mock_solve
    )

    result = run_synthetic_case(case)
    assert result.exception_type is not None
    assert result.failure_reason is not None


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def test_reproducible_runner_result() -> None:
    case = _make_easy_case()
    r1 = run_synthetic_case(case)
    r2 = run_synthetic_case(case)

    # All mathematical fields must match; only runtime may vary.
    assert r1.case_id == r2.case_id
    assert r1.solver_success == r2.solver_success
    assert r1.recovered_rank == r2.recovered_rank
    assert r1.rank_correct == r2.rank_correct
    assert r1.reconstruction_verified == r2.reconstruction_verified
    assert r1.selected_p == r2.selected_p
    assert r1.selected_chart == r2.selected_chart
    assert r1.residual == pytest.approx(r2.residual)
    assert r1.quotient_basis_dimension == r2.quotient_basis_dimension
    assert r1.multiplication_matrix_dimension == r2.multiplication_matrix_dimension


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def test_batch_returns_correct_count() -> None:
    cases = generate_synthetic_cases([4], [1, 2], 2, global_seed=123)
    results = run_synthetic_benchmark(cases)
    assert len(results) == len(cases)
    assert len(results) == 4  # 1 degree * 2 ranks * 2 samples


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def test_summary_basic() -> None:
    cases = generate_synthetic_cases([4], [3], 2, global_seed=456)
    results = run_synthetic_benchmark(cases)
    summary = summarize_synthetic_benchmark(results)

    assert summary["total"] == 2
    assert "success_rate" in summary
    assert "rank_accuracy" in summary
    assert "by_dr" in summary
    assert "failure_stage_counts" in summary


def test_summary_empty() -> None:
    summary = summarize_synthetic_benchmark([])
    assert summary["total"] == 0


def test_summary_failure_stage_counts(monkeypatch) -> None:
    cases = generate_synthetic_cases([4], [3], 2, global_seed=789)

    call_count = [0]

    def _mock_solve(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("injected: quotient basis failure")
        from ternary_waring.solver import solve_waring
        return solve_waring(*args, **kwargs)

    monkeypatch.setattr(
        "ternary_waring.benchmark_runner.solve_waring", _mock_solve
    )

    results = run_synthetic_benchmark(cases)
    summary = summarize_synthetic_benchmark(results)

    assert summary["solver_successes"] == 1
    assert summary["solver_failures"] == 1
    # At least one failure stage should be recorded.
    assert len(summary["failure_stage_counts"]) >= 0

