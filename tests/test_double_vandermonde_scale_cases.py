"""Fast structural checks for Double Vandermonde scale benchmark cases."""

from collections import Counter
from itertools import product

import numpy as np

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    generate_double_vandermonde_scale_cases,
    run_double_vandermonde_scale_benchmark,
    summarize_double_vandermonde_scale_benchmark,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)


DEGREES = (5, 8, 12)
CONFIGS = (
    ("small", 2, 2, 3),
    ("medium", 3, 3, 4),
    ("medium", 3, 4, 5),
    ("large", 4, 4, 6),
    ("large", 4, 5, 7),
    ("extra_large", 5, 5, 8),
)
WEIGHTS = {-3.0, -2.0, -1.0, 1.0, 2.0, 3.0}


def test_scale_manifest_has_expected_90_case_layout() -> None:
    cases = generate_double_vandermonde_scale_cases()

    assert len(cases) == 90
    assert len({case.case_id for case in cases}) == 90
    assert len({case.case_seed for case in cases}) == 90
    assert Counter(case.degree for case in cases) == Counter(
        {degree: 30 for degree in DEGREES}
    )
    assert Counter(
        (
            case.degree,
            case.scale_class,
            case.true_m,
            case.true_n,
            case.true_nnz,
        )
        for case in cases
    ) == Counter(
        {
            (degree, scale_class, m, n, nnz): 5
            for degree in DEGREES
            for scale_class, m, n, nnz in CONFIGS
        }
    )
    for degree in DEGREES:
        assert Counter(
            case.scale_class for case in cases if case.degree == degree
        ) == {
            "small": 5,
            "medium": 10,
            "large": 10,
            "extra_large": 5,
        }


def test_scale_manifest_seed_is_reproducible_and_order_independent() -> None:
    first = generate_double_vandermonde_scale_cases(global_seed=2032)
    second = generate_double_vandermonde_scale_cases(global_seed=2032)

    for left, right in zip(first, second):
        assert left.case_id == right.case_id
        assert left.case_seed == right.case_seed
        assert left.true_support == right.true_support
        np.testing.assert_array_equal(left.true_b, right.true_b)
        np.testing.assert_array_equal(left.true_c, right.true_c)
        np.testing.assert_array_equal(left.true_Gamma, right.true_Gamma)

    identifiers = list(product(DEGREES, range(len(CONFIGS)), range(5)))
    regenerated = [
        benchmark_module._generate_scale_case(2032, *identifier)
        for identifier in reversed(identifiers)
    ]
    regenerated_by_id = {case.case_id: case for case in regenerated}
    for original in first:
        reordered = regenerated_by_id[original.case_id]
        assert reordered.case_seed == original.case_seed
        assert reordered.true_support == original.true_support
        np.testing.assert_array_equal(reordered.true_Gamma, original.true_Gamma)

    changed_seed = generate_double_vandermonde_scale_cases(global_seed=2033)
    assert any(
        not np.array_equal(left.true_b, right.true_b)
        or not np.array_equal(left.true_c, right.true_c)
        or not np.array_equal(left.true_Gamma, right.true_Gamma)
        for left, right in zip(first, changed_seed)
    )


def test_scale_cases_have_covering_support_and_consistent_polynomials() -> None:
    for case in generate_double_vandermonde_scale_cases():
        support = set(case.true_support)

        assert case.global_seed == 2032
        assert case.structure_class == "random_sparse"
        assert case.difficulty_class == "normal"
        assert case.replicate in range(5)
        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert len(support) == case.true_nnz
        assert support == {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0.0
        }
        assert {p for p, _ in support} == set(range(case.true_m))
        assert {q for _, q in support} == set(range(case.true_n))
        assert {
            float(case.true_Gamma[index]) for index in case.true_support
        } <= WEIGHTS

        for nodes in (case.true_b, case.true_c):
            assert len(np.unique(nodes)) == len(nodes)
            if len(nodes) > 1:
                assert np.min(np.diff(np.sort(nodes))) >= 0.35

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


def _mock_scale_result(
    case,
    *,
    success: bool = True,
    rank_gap: int | None = 0,
) -> DoubleVandermondeBenchmarkResult:
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=case.true_m if success else None,
        selected_n=case.true_n if success else None,
        recovered_nnz=case.true_nnz if success else None,
        success=success,
        moment_residual=1e-12 if success else None,
        polynomial_residual=2e-13 if success else None,
        runtime_seconds=0.1,
        successful_grid_count=1 if success else 0,
        support_recovery_evaluable=success,
        support_recovered=True if success else None,
        node_match_error=0.0 if success else None,
        weight_match_error=0.0 if success else None,
        message="mock scale success" if success else "mock scale failure",
        failure_reason=None if success else "mock scale failure",
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        rank_lower_bound=(
            case.true_nnz - rank_gap
            if success and rank_gap is not None
            else None
        ),
        rank_gap=rank_gap if success else None,
        certified_optimal=success and rank_gap == 0,
        scale_class=case.scale_class,
    )


def test_scale_runner_and_summary_reuse_grouped_benchmark_paths(
    monkeypatch,
) -> None:
    cases = [
        case
        for case in generate_double_vandermonde_scale_cases()
        if case.degree == 5 and case.replicate == 0
    ]
    gaps = (0, 1, 2, 0, 1, None)
    results = [
        _mock_scale_result(
            case,
            success=gap is not None,
            rank_gap=gap,
        )
        for case, gap in zip(cases, gaps)
    ]
    captured = {}

    def fake_stability_runner(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        return results

    monkeypatch.setattr(
        benchmark_module,
        "run_double_vandermonde_stability_benchmark",
        fake_stability_runner,
    )

    actual = run_double_vandermonde_scale_benchmark(cases)
    summary = summarize_double_vandermonde_scale_benchmark(actual)

    assert actual is results
    assert captured["manifest"] == cases
    assert captured["kwargs"]["max_m"] == 5
    assert captured["kwargs"]["max_n"] == 5
    assert captured["kwargs"]["n_starts"] == 8
    assert summary["overall"]["total"] == 6
    assert summary["overall"]["success_count"] == 5
    assert summary["overall"]["certified_optimal_count"] == 2
    assert summary["overall"]["rank_gap_zero_count"] == 2
    assert summary["overall"]["rank_gap_one_count"] == 2
    assert summary["overall"]["rank_gap_two_plus_count"] == 1
    assert summary["overall"]["median_rank_gap"] == 1.0
    assert summary["overall"]["max_rank_gap"] == 2
    assert set(summary["by_degree"]) == {5}
    assert set(summary["by_scale_class"]) == {
        "small",
        "medium",
        "large",
        "extra_large",
    }
    assert set(summary["by_true_grid"]) == {
        "2x2",
        "3x3",
        "3x4",
        "4x4",
        "4x5",
        "5x5",
    }
    for groups in (
        summary["by_degree"],
        summary["by_scale_class"],
        summary["by_true_grid"],
    ):
        for metrics in groups.values():
            assert set(metrics) == set(summary["overall"])
