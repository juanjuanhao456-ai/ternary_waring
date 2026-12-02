"""Fast checks for the medium-scale Double Vandermonde stability manifest."""

from collections import Counter

import numpy as np

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    generate_double_vandermonde_high_degree_cases,
    generate_double_vandermonde_stability_cases,
    run_double_vandermonde_high_degree_benchmark,
    run_double_vandermonde_stability_benchmark,
    summarize_double_vandermonde_high_degree_benchmark,
    summarize_double_vandermonde_stability_benchmark,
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
NORMAL_WEIGHTS = {-3.0, -2.0, -1.0, 1.0, 2.0, 3.0}
HIGH_DEGREES = (9, 10, 12, 15)


def test_high_degree_manifest_has_expected_200_case_layout() -> None:
    cases = generate_double_vandermonde_high_degree_cases()

    assert len(cases) == 200
    assert len({case.case_id for case in cases}) == 200
    assert len({case.case_seed for case in cases}) == 200
    assert Counter(case.degree for case in cases) == Counter(
        {degree: 50 for degree in HIGH_DEGREES}
    )
    assert Counter(
        (case.degree, case.structure_class) for case in cases
    ) == Counter(
        {
            (degree, structure_class): 10
            for degree in HIGH_DEGREES
            for structure_class in STRUCTURES
        }
    )
    for degree in HIGH_DEGREES:
        for structure_class in STRUCTURES:
            assert Counter(
                case.difficulty_class
                for case in cases
                if case.degree == degree
                and case.structure_class == structure_class
            ) == {
                "normal": 4,
                "closer_nodes": 3,
                "weight_imbalance": 3,
            }


def test_high_degree_manifest_seed_2031_is_reproducible() -> None:
    first = generate_double_vandermonde_high_degree_cases(global_seed=2031)
    second = generate_double_vandermonde_high_degree_cases(global_seed=2031)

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

    regenerated = [
        benchmark_module._generate_stability_case(
            2031,
            case.degree,
            case.structure_class,
            case.replicate,
        )
        for case in reversed(first)
    ]
    regenerated_by_id = {case.case_id: case for case in regenerated}
    for original in first:
        reordered = regenerated_by_id[original.case_id]
        assert reordered.case_seed == original.case_seed
        np.testing.assert_array_equal(reordered.true_Gamma, original.true_Gamma)


def test_high_degree_cases_obey_structure_and_polynomial_constraints() -> None:
    for case in generate_double_vandermonde_high_degree_cases():
        support = set(case.true_support)
        active_rows = {p for p, _ in support}
        active_columns = {q for _, q in support}

        assert case.global_seed == 2031
        assert case.degree in HIGH_DEGREES
        assert case.replicate in range(10)
        assert case.true_m <= 3
        assert case.true_n <= 3
        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert len(support) == case.true_nnz
        assert support == {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0.0
        }

        if case.structure_class == "shared_b":
            assert active_rows == {0}
            assert active_columns == set(range(case.true_n))
        elif case.structure_class == "shared_c":
            assert active_rows == set(range(case.true_m))
            assert active_columns == {0}
        elif case.structure_class == "l_shape":
            assert (case.true_m, case.true_n, case.true_nnz) == (2, 2, 3)
            assert active_rows == {0, 1}
            assert active_columns == {0, 1}
        elif case.structure_class == "fully_distinct":
            assert len(active_rows) == case.true_m
            assert len(active_columns) == case.true_n
            assert all(
                sum(p == row for p, _ in support) == 1
                for row in active_rows
            )
            assert all(
                sum(q == column for _, q in support) == 1
                for column in active_columns
            )
        else:
            assert case.structure_class == "random_sparse"
            assert active_rows == set(range(case.true_m))
            assert active_columns == set(range(case.true_n))

        active_weights = np.abs(
            np.asarray([case.true_Gamma[index] for index in case.true_support])
        )
        if case.difficulty_class == "weight_imbalance":
            assert np.max(active_weights) / np.min(active_weights) == 10.0
        else:
            assert set(
                float(case.true_Gamma[index]) for index in case.true_support
            ) <= NORMAL_WEIGHTS

        for nodes in (case.true_b, case.true_c):
            if len(nodes) < 2:
                continue
            gaps = np.diff(np.sort(nodes))
            if case.difficulty_class == "closer_nodes":
                assert np.min(gaps) >= 0.08
                assert np.max(gaps) <= 0.18
            else:
                assert np.min(gaps) >= 0.35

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


def test_stability_manifest_has_frozen_300_case_layout() -> None:
    cases = generate_double_vandermonde_stability_cases()

    assert len(cases) == 300
    assert len({case.case_id for case in cases}) == 300
    assert len({case.case_seed for case in cases}) == 300
    assert Counter(case.degree for case in cases) == Counter(
        {degree: 50 for degree in range(3, 9)}
    )
    assert Counter(
        (case.degree, case.structure_class) for case in cases
    ) == Counter(
        {
            (degree, structure_class): 10
            for degree in range(3, 9)
            for structure_class in STRUCTURES
        }
    )
    for degree in range(3, 9):
        for structure_class in STRUCTURES:
            difficulty_counts = Counter(
                case.difficulty_class
                for case in cases
                if case.degree == degree
                and case.structure_class == structure_class
            )
            assert difficulty_counts == {
                "normal": 4,
                "closer_nodes": 3,
                "weight_imbalance": 3,
            }


def test_stability_manifest_is_reproducible_and_order_independent() -> None:
    first = generate_double_vandermonde_stability_cases(global_seed=2030)
    second = generate_double_vandermonde_stability_cases(global_seed=2030)

    for left, right in zip(first, second):
        assert left.case_id == right.case_id
        assert left.case_seed == right.case_seed
        np.testing.assert_array_equal(left.true_b, right.true_b)
        np.testing.assert_array_equal(left.true_c, right.true_c)
        np.testing.assert_array_equal(left.true_Gamma, right.true_Gamma)

    identifiers = [
        (case.degree, case.structure_class, case.replicate) for case in first
    ]
    regenerated = [
        benchmark_module._generate_stability_case(2030, *identifier)
        for identifier in reversed(identifiers)
    ]
    regenerated_by_id = {case.case_id: case for case in regenerated}
    for original in first:
        reordered = regenerated_by_id[original.case_id]
        assert reordered.case_seed == original.case_seed
        np.testing.assert_array_equal(reordered.true_Gamma, original.true_Gamma)


def test_stability_manifest_changes_with_global_seed() -> None:
    seed_2030 = generate_double_vandermonde_stability_cases(global_seed=2030)
    seed_2031 = generate_double_vandermonde_stability_cases(global_seed=2031)

    assert any(
        not np.array_equal(left.true_b, right.true_b)
        or not np.array_equal(left.true_c, right.true_c)
        or not np.array_equal(left.true_Gamma, right.true_Gamma)
        for left, right in zip(seed_2030, seed_2031)
    )


def test_stability_cases_obey_structure_difficulty_and_gamma_constraints() -> None:
    for case in generate_double_vandermonde_stability_cases():
        support = set(case.true_support)
        active_rows = {p for p, _ in support}
        active_columns = {q for _, q in support}
        assert case.replicate in range(10)
        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert len(support) == case.true_nnz
        assert support == {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0.0
        }

        if case.structure_class == "shared_b":
            assert active_rows == {0}
            assert active_columns == set(range(case.true_n))
        elif case.structure_class == "shared_c":
            assert active_rows == set(range(case.true_m))
            assert active_columns == {0}
        elif case.structure_class == "l_shape":
            assert case.true_m == case.true_n == 2
            assert len(support) == 3
            assert active_rows == {0, 1}
            assert active_columns == {0, 1}
        elif case.structure_class == "fully_distinct":
            assert len(active_rows) == case.true_m
            assert len(active_columns) == case.true_n
            assert all(sum(p == row for p, _ in support) == 1 for row in active_rows)
            assert all(
                sum(q == column for _, q in support) == 1
                for column in active_columns
            )
        else:
            assert case.structure_class == "random_sparse"
            assert active_rows == set(range(case.true_m))
            assert active_columns == set(range(case.true_n))

        active_weights = np.abs(
            np.asarray([case.true_Gamma[index] for index in case.true_support])
        )
        if case.difficulty_class == "weight_imbalance":
            assert np.max(active_weights) / np.min(active_weights) == 10.0
        else:
            assert set(
                float(case.true_Gamma[index]) for index in case.true_support
            ) <= NORMAL_WEIGHTS

        for nodes in (case.true_b, case.true_c):
            if len(nodes) < 2:
                continue
            gaps = np.diff(np.sort(nodes))
            if case.difficulty_class == "closer_nodes":
                assert np.min(gaps) >= 0.08
                assert np.max(gaps) <= 0.18
            else:
                assert np.min(gaps) >= 0.35


def test_stability_polynomials_match_planted_parameters() -> None:
    for case in generate_double_vandermonde_stability_cases():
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


def _mock_result(
    case,
    *,
    success: bool,
    grid_match: bool,
    nnz_match: bool,
    support_evaluable: bool,
    support_recovered: bool | None,
    moment_residual: float | None,
    polynomial_residual: float | None,
    runtime: float,
    rank_lower_bound: int | None = None,
    rank_gap: int | None = None,
) -> DoubleVandermondeBenchmarkResult:
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=case.true_m if grid_match else None,
        selected_n=case.true_n if grid_match else None,
        recovered_nnz=case.true_nnz if nnz_match else None,
        success=success,
        moment_residual=moment_residual,
        polynomial_residual=polynomial_residual,
        runtime_seconds=runtime,
        successful_grid_count=1 if success else 0,
        support_recovery_evaluable=support_evaluable,
        support_recovered=support_recovered,
        node_match_error=0.0 if support_evaluable else None,
        weight_match_error=0.0 if support_recovered else None,
        message="mock stability result",
        failure_reason=None if success else "mock failure",
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        rank_lower_bound=rank_lower_bound,
        rank_gap=rank_gap,
        certified_optimal=rank_gap == 0 if rank_gap is not None else False,
    )


def test_high_degree_runner_and_summary_reuse_grouped_stability_paths(
    monkeypatch,
) -> None:
    cases = generate_double_vandermonde_high_degree_cases()[:3]
    results = [
        _mock_result(
            case,
            success=True,
            grid_match=True,
            nnz_match=True,
            support_evaluable=True,
            support_recovered=True,
            moment_residual=0.0,
            polynomial_residual=0.0,
            runtime=0.1,
            rank_lower_bound=case.true_nnz - gap,
            rank_gap=gap,
        )
        for case, gap in zip(cases, (0, 1, 2))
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

    actual = run_double_vandermonde_high_degree_benchmark(
        cases,
        max_m=3,
        max_n=3,
        n_starts=4,
        residual_tol=1e-7,
    )
    summary = summarize_double_vandermonde_high_degree_benchmark(actual)

    assert actual is results
    assert captured["manifest"] == cases
    assert captured["kwargs"]["max_m"] == 3
    assert captured["kwargs"]["max_n"] == 3
    assert captured["kwargs"]["n_starts"] == 4
    assert captured["kwargs"]["residual_tol"] == 1e-7
    assert summary["overall"]["certified_optimal_count"] == 1
    assert summary["overall"]["certified_optimal_rate"] == 1 / 3
    assert summary["overall"]["rank_gap_zero_count"] == 1
    assert summary["overall"]["rank_gap_one_count"] == 1
    assert summary["overall"]["rank_gap_two_plus_count"] == 1
    assert summary["overall"]["median_rank_gap"] == 1.0
    assert summary["overall"]["max_rank_gap"] == 2
    assert set(summary["by_degree"]) == {9}


def test_stability_runner_delegates_to_existing_batch_runner(monkeypatch) -> None:
    cases = generate_double_vandermonde_stability_cases()[:2]
    sentinel = [
        _mock_result(
            cases[0],
            success=True,
            grid_match=True,
            nnz_match=True,
            support_evaluable=True,
            support_recovered=True,
            moment_residual=0.0,
            polynomial_residual=0.0,
            runtime=0.1,
        )
    ]
    captured = {}

    def fake_batch(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(
        benchmark_module,
        "run_double_vandermonde_correctness_benchmark",
        fake_batch,
    )
    result = run_double_vandermonde_stability_benchmark(
        cases,
        max_m=2,
        max_n=3,
        n_starts=4,
        init_scale=1.5,
        residual_tol=1e-7,
    )

    assert result is sentinel
    assert captured["manifest"] == cases
    assert captured["kwargs"] == {
        "max_m": 2,
        "max_n": 3,
        "n_starts": 4,
        "init_scale": 1.5,
        "residual_tol": 1e-7,
        "optimizer_gtol": 1e-8,
        "progress_callback": None,
    }


def test_stability_summary_groups_all_required_dimensions() -> None:
    cases = generate_double_vandermonde_stability_cases()
    normal = next(
        case
        for case in cases
        if case.degree == 3
        and case.structure_class == "shared_b"
        and case.difficulty_class == "normal"
    )
    closer = next(
        case
        for case in cases
        if case.degree == 3
        and case.structure_class == "shared_b"
        and case.difficulty_class == "closer_nodes"
    )
    imbalance = next(
        case
        for case in cases
        if case.degree == 4
        and case.structure_class == "l_shape"
        and case.difficulty_class == "weight_imbalance"
    )
    results = [
        _mock_result(
            normal,
            success=True,
            grid_match=True,
            nnz_match=True,
            support_evaluable=True,
            support_recovered=True,
            moment_residual=1.0,
            polynomial_residual=2.0,
            runtime=1.0,
        ),
        _mock_result(
            closer,
            success=False,
            grid_match=False,
            nnz_match=False,
            support_evaluable=False,
            support_recovered=None,
            moment_residual=None,
            polynomial_residual=None,
            runtime=2.0,
        ),
        _mock_result(
            imbalance,
            success=True,
            grid_match=True,
            nnz_match=True,
            support_evaluable=True,
            support_recovered=False,
            moment_residual=3.0,
            polynomial_residual=4.0,
            runtime=3.0,
        ),
    ]

    summary = summarize_double_vandermonde_stability_benchmark(results)
    overall = summary["overall"]
    assert overall == {
        "total": 3,
        "success_count": 2,
        "success_rate": 2 / 3,
        "selected_grid_match_count": 2,
        "selected_grid_match_rate": 2 / 3,
        "recovered_nnz_match_count": 2,
        "recovered_nnz_match_rate": 2 / 3,
        "support_recovery_evaluable_count": 2,
        "support_recovery_success_count": 1,
        "support_recovery_success_rate": 0.5,
        "median_moment_residual": 2.0,
        "max_moment_residual": 3.0,
        "median_polynomial_residual": 3.0,
        "max_polynomial_residual": 4.0,
        "median_runtime_seconds": 2.0,
        "total_runtime_seconds": 6.0,
        "rank_lower_bound_evaluable_count": 0,
        "rank_gap_evaluable_count": 0,
        "certified_optimal_count": 0,
        "certified_optimal_rate": None,
        "rank_gap_zero_count": 0,
        "rank_gap_zero_rate": None,
        "rank_gap_one_count": 0,
        "rank_gap_two_plus_count": 0,
        "median_rank_gap": None,
        "max_rank_gap": None,
    }
    assert set(summary["by_degree"]) == {3, 4}
    assert summary["by_degree"][3]["total"] == 2
    assert summary["by_structure_class"]["shared_b"]["success_rate"] == 0.5
    assert summary["by_structure_class"]["l_shape"]["success_rate"] == 1.0
    assert set(summary["by_difficulty_class"]) == {
        "normal",
        "closer_nodes",
        "weight_imbalance",
    }
    for groups in (
        summary["by_degree"],
        summary["by_structure_class"],
        summary["by_difficulty_class"],
    ):
        for metrics in groups.values():
            assert set(metrics) == set(overall)
