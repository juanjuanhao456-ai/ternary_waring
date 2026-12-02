"""Fast targeted tests for the Double Vandermonde ablation framework."""

from types import SimpleNamespace

import ternary_waring.double_vandermonde_sparse.ablation as ablation_module
from ternary_waring.double_vandermonde_sparse.ablation import (
    FIXED_GRID,
    FULL,
    NO_PRUNING,
    SINGLE_START,
    DoubleVandermondeAblationResult,
    DoubleVandermondeAblationVariantResult,
    benchmark_double_vandermonde_ablation_case,
    run_double_vandermonde_ablation_benchmark,
    summarize_double_vandermonde_ablation_benchmark,
)
from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_comparison_cases,
)


def _solver_result(*, nnz=2, residual=1e-12, m=None, n=None):
    values = {
        "success": True,
        "nnz": nnz,
        "polynomial_residual": residual,
        "message": "mock success",
    }
    if m is not None:
        values["selected_m"] = m
    if n is not None:
        values["selected_n"] = n
    return SimpleNamespace(**values)


def test_case_runs_safe_variants_on_same_polynomial_and_bound_once(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_comparison_cases()[0]
    lower_bound_calls = []
    auto_calls = []
    fixed_calls = []

    def fake_bound(poly):
        lower_bound_calls.append(poly)
        return 2, {0: 1, 1: 2}

    def fake_auto(poly, **kwargs):
        auto_calls.append((poly, kwargs))
        return _solver_result(nnz=2, m=1, n=2)

    def fake_fixed(poly, **kwargs):
        fixed_calls.append((poly, kwargs))
        return _solver_result(nnz=3)

    monkeypatch.setattr(
        ablation_module, "catalecticant_rank_lower_bound", fake_bound
    )
    monkeypatch.setattr(
        ablation_module, "solve_double_vandermonde_auto_mn", fake_auto
    )
    monkeypatch.setattr(
        ablation_module,
        "solve_double_vandermonde_polynomial_auto_init",
        fake_fixed,
    )

    result = benchmark_double_vandermonde_ablation_case(case)
    variants = {metric.variant: metric for metric in result.variants}

    assert lower_bound_calls == [case.polynomial]
    assert [call[1]["n_starts"] for call in auto_calls] == [8, 1]
    assert all(call[0] is case.polynomial for call in auto_calls + fixed_calls)
    assert all(call[1]["seed"] == case.case_seed for call in auto_calls)
    assert fixed_calls[0][1]["m"] == 3
    assert fixed_calls[0][1]["n"] == 3
    assert fixed_calls[0][1]["n_starts"] == 8
    assert variants[FULL].selected_m == 1
    assert variants[FULL].selected_n == 2
    assert variants[SINGLE_START].success
    assert variants[FIXED_GRID].selected_m == 3
    assert variants[FIXED_GRID].selected_n == 3
    assert variants[FIXED_GRID].rank_gap == 1
    assert not variants[NO_PRUNING].available
    assert not variants[NO_PRUNING].success
    assert "no safe API" in variants[NO_PRUNING].failure_reason


def test_lower_bound_failure_does_not_change_solver_success(monkeypatch) -> None:
    case = generate_double_vandermonde_comparison_cases()[0]
    monkeypatch.setattr(
        ablation_module,
        "catalecticant_rank_lower_bound",
        lambda poly: (_ for _ in ()).throw(RuntimeError("unavailable")),
    )
    monkeypatch.setattr(
        ablation_module,
        "solve_double_vandermonde_auto_mn",
        lambda poly, **kwargs: _solver_result(m=1, n=2),
    )
    monkeypatch.setattr(
        ablation_module,
        "solve_double_vandermonde_polynomial_auto_init",
        lambda poly, **kwargs: _solver_result(),
    )

    result = benchmark_double_vandermonde_ablation_case(case)

    assert not result.lower_bound_evaluable
    for metric in result.variants[:3]:
        assert metric.success
        assert metric.rank_lower_bound is None
        assert metric.rank_gap is None
        assert not metric.certified_optimal


def test_variant_failure_is_isolated(monkeypatch) -> None:
    case = generate_double_vandermonde_comparison_cases()[0]
    call_count = 0

    def selective_auto(poly, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("full failed")
        return _solver_result(m=1, n=2)

    monkeypatch.setattr(
        ablation_module, "catalecticant_rank_lower_bound", lambda poly: (2, {})
    )
    monkeypatch.setattr(
        ablation_module, "solve_double_vandermonde_auto_mn", selective_auto
    )
    monkeypatch.setattr(
        ablation_module,
        "solve_double_vandermonde_polynomial_auto_init",
        lambda poly, **kwargs: _solver_result(),
    )

    result = benchmark_double_vandermonde_ablation_case(case)
    variants = {metric.variant: metric for metric in result.variants}

    assert not variants[FULL].success
    assert variants[FULL].failure_reason == "RuntimeError: full failed"
    assert variants[SINGLE_START].success
    assert variants[FIXED_GRID].success


def _metric(
    variant,
    *,
    available=True,
    success=True,
    nnz=2,
    runtime=1.0,
    residual=1e-12,
    gap=0,
):
    return DoubleVandermondeAblationVariantResult(
        variant=variant,
        available=available,
        success=success,
        recovered_nnz=nnz if success else None,
        selected_m=1 if available else None,
        selected_n=2 if available else None,
        polynomial_residual=residual if success else None,
        runtime_seconds=runtime,
        rank_lower_bound=2,
        rank_gap=gap if success else None,
        certified_optimal=success and gap == 0,
        failure_reason=None if success else "mock failure",
    )


def test_summary_reports_variant_metrics_and_deltas() -> None:
    records = [
        DoubleVandermondeAblationResult(
            case_id="case-1",
            structure_class="shared_b",
            degree=3,
            planted_nnz=2,
            rank_lower_bound=2,
            lower_bound_evaluable=True,
            variants=(
                _metric(FULL, runtime=4.0),
                _metric(SINGLE_START, runtime=1.0, nnz=3, gap=1),
                _metric(FIXED_GRID, runtime=2.0),
                _metric(NO_PRUNING, available=False, success=False),
            ),
        ),
        DoubleVandermondeAblationResult(
            case_id="case-2",
            structure_class="shared_c",
            degree=4,
            planted_nnz=2,
            rank_lower_bound=2,
            lower_bound_evaluable=True,
            variants=(
                _metric(FULL, runtime=6.0),
                _metric(SINGLE_START, success=False, runtime=2.0),
                _metric(FIXED_GRID, runtime=4.0, nnz=4, gap=2),
                _metric(NO_PRUNING, available=False, success=False),
            ),
        ),
    ]

    summary = summarize_double_vandermonde_ablation_benchmark(records)
    full = summary["variants"][FULL]
    single = summary["variants"][SINGLE_START]
    fixed = summary["variants"][FIXED_GRID]

    assert summary["total_cases"] == 2
    assert full["success_rate"] == 1.0
    assert full["certified_optimal_rate"] == 1.0
    assert full["median_recovered_nnz"] == 2.0
    assert full["median_runtime_seconds"] == 5.0
    assert single["success_rate"] == 0.5
    assert single["max_rank_gap"] == 1.0
    assert fixed["median_recovered_nnz"] == 3.0
    assert summary["relative_to_full"][SINGLE_START][
        "success_rate_delta"
    ] == -0.5
    assert summary["relative_to_full"][FIXED_GRID][
        "median_recovered_nnz_delta"
    ] == 1.0
    assert summary["relative_to_full"][FIXED_GRID][
        "median_runtime_seconds_delta"
    ] == -2.0
    assert summary["variants"][NO_PRUNING]["available_count"] == 0
    assert summary["relative_to_full"][NO_PRUNING][
        "success_rate_delta"
    ] is None
    assert not summary["no_pruning_available"]


def test_batch_isolates_unexpected_case_failure(monkeypatch) -> None:
    cases = generate_double_vandermonde_comparison_cases()[:2]
    expected = benchmark_double_vandermonde_ablation_case
    calls = 0

    def fake_case(case, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("case-local failure")
        monkeypatch.setattr(
            ablation_module,
            "catalecticant_rank_lower_bound",
            lambda poly: (2, {}),
        )
        monkeypatch.setattr(
            ablation_module,
            "solve_double_vandermonde_auto_mn",
            lambda poly, **options: _solver_result(m=1, n=2),
        )
        monkeypatch.setattr(
            ablation_module,
            "solve_double_vandermonde_polynomial_auto_init",
            lambda poly, **options: _solver_result(),
        )
        return expected(case, **kwargs)

    monkeypatch.setattr(
        ablation_module, "benchmark_double_vandermonde_ablation_case", fake_case
    )
    results = run_double_vandermonde_ablation_benchmark(cases)

    assert len(results) == 2
    assert not results[0].variants[0].success
    assert results[0].variants[0].failure_reason == (
        "RuntimeError: case-local failure"
    )
    assert results[1].variants[0].success
