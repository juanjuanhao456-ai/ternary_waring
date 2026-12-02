"""Targeted tests for shared-polynomial baseline comparison."""

from collections import Counter
from types import SimpleNamespace

import numpy as np

import ternary_waring.double_vandermonde_sparse.comparison as comparison_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_comparison_cases,
)
from ternary_waring.double_vandermonde_sparse.comparison import (
    DoubleVandermondeBaselineComparisonResult,
    SolverComparisonMetrics,
    benchmark_double_vandermonde_against_baseline_case,
    run_double_vandermonde_baseline_comparison,
    summarize_double_vandermonde_baseline_comparison,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)


STRUCTURES = {
    "shared_b",
    "shared_c",
    "l_shape",
    "fully_distinct",
    "random_sparse",
}


def test_comparison_manifest_has_expected_60_case_layout() -> None:
    cases = generate_double_vandermonde_comparison_cases()

    assert len(cases) == 60
    assert len({case.case_id for case in cases}) == 60
    assert len({case.case_seed for case in cases}) == 60
    assert Counter(case.degree for case in cases) == Counter(
        {degree: 15 for degree in (3, 4, 5, 6)}
    )
    assert Counter(
        (case.degree, case.structure_class) for case in cases
    ) == Counter(
        {
            (degree, structure): 3
            for degree in (3, 4, 5, 6)
            for structure in STRUCTURES
        }
    )


def test_comparison_manifest_seed_2033_is_reproducible() -> None:
    first = generate_double_vandermonde_comparison_cases(global_seed=2033)
    second = generate_double_vandermonde_comparison_cases(global_seed=2033)

    for left, right in zip(first, second):
        assert left.case_id == right.case_id
        assert left.case_seed == right.case_seed
        assert left.true_support == right.true_support
        np.testing.assert_array_equal(left.true_b, right.true_b)
        np.testing.assert_array_equal(left.true_c, right.true_c)
        np.testing.assert_array_equal(left.true_Gamma, right.true_Gamma)
        np.testing.assert_array_equal(
            left.polynomial.normalized_vector(),
            right.polynomial.normalized_vector(),
        )


def test_comparison_cases_preserve_planted_polynomial_consistency() -> None:
    for case in generate_double_vandermonde_comparison_cases():
        polynomial_moments, polynomial_indices = polynomial_to_moment_vector(
            case.polynomial
        )
        parameter_moments, parameter_indices = moments_from_parameters(
            case.degree,
            case.true_b,
            case.true_c,
            case.true_Gamma,
        )

        assert polynomial_indices == parameter_indices
        np.testing.assert_allclose(
            polynomial_moments,
            parameter_moments,
            rtol=1e-12,
            atol=1e-12,
        )


def test_single_case_uses_same_polynomial_and_computes_bound_once(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_comparison_cases()[0]
    observed_polynomials = []
    lower_bound_calls = 0

    def fake_lower_bound(poly):
        nonlocal lower_bound_calls
        lower_bound_calls += 1
        observed_polynomials.append(poly)
        return 2, {0: 1, 1: 2}

    def fake_double(poly, **kwargs):
        observed_polynomials.append(poly)
        return SimpleNamespace(
            success=True,
            nnz=2,
            polynomial_residual=1e-12,
            message="double success",
        )

    def fake_baseline(poly, **kwargs):
        observed_polynomials.append(poly)
        cached_bound, _ = (
            comparison_module.rank_diagnostics.catalecticant_rank_lower_bound(
                poly
            )
        )
        assert cached_bound == 2
        return SimpleNamespace(rank=2, residual=2e-12)

    monkeypatch.setattr(
        comparison_module,
        "catalecticant_rank_lower_bound",
        fake_lower_bound,
    )
    monkeypatch.setattr(
        comparison_module,
        "solve_double_vandermonde_auto_mn",
        fake_double,
    )
    monkeypatch.setattr(comparison_module, "solve_waring", fake_baseline)

    result = benchmark_double_vandermonde_against_baseline_case(case)

    assert lower_bound_calls == 1
    assert all(poly is case.polynomial for poly in observed_polynomials)
    assert result.rank_lower_bound == 2
    assert result.lower_bound_evaluable
    assert result.double_vandermonde.success
    assert result.double_vandermonde.recovered_rank == 2
    assert result.double_vandermonde.rank_gap == 0
    assert result.double_vandermonde.certified_optimal
    assert result.baseline.success
    assert result.baseline.recovered_rank == 2
    assert result.baseline.rank_gap == 0
    assert result.baseline.certified_optimal


def test_baseline_failure_is_isolated_from_double_vandermonde(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_comparison_cases()[0]
    monkeypatch.setattr(
        comparison_module,
        "catalecticant_rank_lower_bound",
        lambda poly: (1, {0: 1}),
    )
    monkeypatch.setattr(
        comparison_module,
        "solve_double_vandermonde_auto_mn",
        lambda poly, **kwargs: SimpleNamespace(
            success=True,
            nnz=2,
            polynomial_residual=1e-12,
            message="double success",
        ),
    )

    def failing_baseline(poly, **kwargs):
        raise RuntimeError("simulated baseline failure")

    monkeypatch.setattr(comparison_module, "solve_waring", failing_baseline)

    result = benchmark_double_vandermonde_against_baseline_case(case)

    assert result.double_vandermonde.success
    assert result.double_vandermonde.rank_gap == 1
    assert not result.double_vandermonde.certified_optimal
    assert not result.baseline.success
    assert result.baseline.recovered_rank is None
    assert result.baseline.rank_gap is None
    assert result.baseline.failure_stage is None
    assert result.baseline.failure_reason == (
        "RuntimeError: simulated baseline failure"
    )


def _metrics(
    *,
    success: bool,
    recovered_rank: int | None,
    residual: float | None,
    runtime: float,
    gap: int | None,
) -> SolverComparisonMetrics:
    return SolverComparisonMetrics(
        success=success,
        recovered_rank=recovered_rank,
        polynomial_residual=residual,
        runtime_seconds=runtime,
        failure_stage=None,
        failure_reason=None if success else "synthetic failure",
        rank_gap=gap,
        certified_optimal=gap == 0 if gap is not None else False,
    )


def test_batch_continues_and_summary_compares_both_solvers(
    monkeypatch,
) -> None:
    cases = generate_double_vandermonde_comparison_cases()[:2]
    records = [
        DoubleVandermondeBaselineComparisonResult(
            case_id=cases[0].case_id,
            structure_class=cases[0].structure_class,
            degree=cases[0].degree,
            planted_nnz=cases[0].true_nnz,
            rank_lower_bound=2,
            lower_bound_evaluable=True,
            double_vandermonde=_metrics(
                success=True,
                recovered_rank=2,
                residual=1e-12,
                runtime=1.0,
                gap=0,
            ),
            baseline=_metrics(
                success=True,
                recovered_rank=3,
                residual=2e-12,
                runtime=2.0,
                gap=1,
            ),
        ),
        DoubleVandermondeBaselineComparisonResult(
            case_id=cases[1].case_id,
            structure_class=cases[1].structure_class,
            degree=cases[1].degree,
            planted_nnz=cases[1].true_nnz,
            rank_lower_bound=2,
            lower_bound_evaluable=True,
            double_vandermonde=_metrics(
                success=True,
                recovered_rank=4,
                residual=3e-12,
                runtime=3.0,
                gap=2,
            ),
            baseline=_metrics(
                success=False,
                recovered_rank=None,
                residual=None,
                runtime=4.0,
                gap=None,
            ),
        ),
    ]
    calls = 0

    def fake_single(case, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        if index == 0:
            return records[0]
        raise RuntimeError("unexpected case-local failure")

    monkeypatch.setattr(
        comparison_module,
        "benchmark_double_vandermonde_against_baseline_case",
        fake_single,
    )
    batch = run_double_vandermonde_baseline_comparison(cases)

    assert len(batch) == 2
    assert batch[0] is records[0]
    assert not batch[1].double_vandermonde.success
    assert not batch[1].baseline.success

    summary = summarize_double_vandermonde_baseline_comparison(records)
    double_summary = summary["overall"]["double_vandermonde"]
    baseline_summary = summary["overall"]["baseline"]
    assert double_summary["success_rate"] == 1.0
    assert double_summary["certified_optimal_rate"] == 0.5
    assert double_summary["median_rank_gap"] == 1.0
    assert double_summary["max_rank_gap"] == 2.0
    assert double_summary["median_polynomial_residual"] == 2e-12
    assert double_summary["median_runtime_seconds"] == 2.0
    assert baseline_summary["success_rate"] == 0.5
    assert baseline_summary["certified_optimal_rate"] == 0.0
    assert baseline_summary["median_rank_gap"] == 1.0
    assert baseline_summary["median_polynomial_residual"] == 2e-12
    assert baseline_summary["median_runtime_seconds"] == 3.0
    assert summary["overall"]["rank_difference_evaluable_count"] == 1
    assert summary["overall"]["rank_difference_counts"] == {"-1": 1}
    assert summary["overall"]["median_rank_difference"] == -1.0
    assert summary["overall"]["min_rank_difference"] == -1
    assert summary["overall"]["max_rank_difference"] == -1
    assert set(summary["by_degree"]) == {cases[0].degree}
    assert set(summary["by_structure_class"]) == {
        cases[0].structure_class
    }
