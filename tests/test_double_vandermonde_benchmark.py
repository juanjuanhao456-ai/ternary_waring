"""Tests for held-out Double Vandermonde correctness-case generation."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkCase,
    DoubleVandermondeBenchmarkResult,
    benchmark_double_vandermonde_case,
    generate_double_vandermonde_correctness_cases,
    generate_double_vandermonde_stress_cases,
    run_double_vandermonde_correctness_benchmark,
    summarize_double_vandermonde_correctness_benchmark,
    summarize_double_vandermonde_stress_benchmark,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)


WEIGHT_CHOICES = {-3.0, -2.0, -1.0, 1.0, 2.0, 3.0}


def test_stress_suite_has_expected_six_case_layout() -> None:
    cases = generate_double_vandermonde_stress_cases()

    assert len(cases) == 6
    assert len({case.case_id for case in cases}) == 6
    assert len({case.case_seed for case in cases}) == 6
    assert Counter(
        (case.degree, case.true_m, case.true_n, case.true_nnz)
        for case in cases
    ) == Counter(
        {
            (5, 3, 3, 4): 1,
            (5, 3, 4, 5): 1,
            (5, 4, 4, 6): 1,
            (6, 3, 3, 4): 1,
            (6, 3, 4, 5): 1,
            (6, 4, 4, 6): 1,
        }
    )


def test_stress_cases_are_reproducible_and_cover_every_row_and_column() -> None:
    first = generate_double_vandermonde_stress_cases(global_seed=2028)
    second = generate_double_vandermonde_stress_cases(global_seed=2028)

    for left, right in zip(first, second):
        np.testing.assert_array_equal(left.true_b, right.true_b)
        np.testing.assert_array_equal(left.true_c, right.true_c)
        np.testing.assert_array_equal(left.true_Gamma, right.true_Gamma)
        assert left.case_seed == right.case_seed
        assert left.structure_class == "stress_random_sparse"
        assert np.count_nonzero(left.true_Gamma) == left.true_nnz
        assert {p for p, _ in left.true_support} == set(range(left.true_m))
        assert {q for _, q in left.true_support} == set(range(left.true_n))
        assert {
            float(left.true_Gamma[p, q]) for p, q in left.true_support
        } <= WEIGHT_CHOICES
        for nodes in (left.true_b, left.true_c):
            assert np.min(np.diff(np.sort(nodes))) >= 0.35

        polynomial_moments, polynomial_indices = polynomial_to_moment_vector(
            left.polynomial
        )
        parameter_moments, parameter_indices = moments_from_parameters(
            left.degree,
            left.true_b,
            left.true_c,
            left.true_Gamma,
        )
        assert polynomial_indices == parameter_indices
        np.testing.assert_allclose(
            polynomial_moments,
            parameter_moments,
            rtol=1e-13,
            atol=1e-13,
        )

    changed_seed = generate_double_vandermonde_stress_cases(global_seed=2029)
    assert any(
        not np.array_equal(left.true_b, changed.true_b)
        or not np.array_equal(left.true_c, changed.true_c)
        or not np.array_equal(left.true_Gamma, changed.true_Gamma)
        for left, changed in zip(first, changed_seed)
    )


def test_stress_summary_focuses_on_success_residual_and_runtime() -> None:
    case = generate_double_vandermonde_stress_cases()[0]
    results = [
        _summary_result(
            case,
            success=True,
            selected_m=case.true_m,
            selected_n=case.true_n,
            recovered_nnz=case.true_nnz,
            support_evaluable=False,
            support_recovered=None,
            moment_residual=1e-10,
            polynomial_residual=2e-11,
            runtime=3.0,
        )
    ]

    summary = summarize_double_vandermonde_stress_benchmark(results)

    assert summary == {
        "total": 1,
        "success_count": 1,
        "success_rate": 1.0,
        "median_moment_residual": 1e-10,
        "max_moment_residual": 1e-10,
        "median_polynomial_residual": 2e-11,
        "max_polynomial_residual": 2e-11,
        "total_runtime_seconds": 3.0,
        "median_runtime_seconds": 3.0,
        "max_runtime_seconds": 3.0,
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


def test_correctness_suite_has_expected_45_case_layout() -> None:
    cases = generate_double_vandermonde_correctness_cases()

    assert len(cases) == 45
    assert len({case.case_id for case in cases}) == 45
    assert len({case.case_seed for case in cases}) == 45
    counts = Counter((case.degree, case.structure_class) for case in cases)
    assert set(counts.values()) == {3}
    assert set(counts) == {
        (degree, structure_class)
        for degree in (3, 4, 5)
        for structure_class in (
            "shared_b",
            "shared_c",
            "l_shape",
            "fully_distinct",
            "random_sparse",
        )
    }


def test_seed_2027_generation_is_exactly_reproducible() -> None:
    first = generate_double_vandermonde_correctness_cases(global_seed=2027)
    second = generate_double_vandermonde_correctness_cases(global_seed=2027)

    for left, right in zip(first, second):
        assert isinstance(left, DoubleVandermondeBenchmarkCase)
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


def test_changing_global_seed_changes_planted_parameters() -> None:
    seed_2027 = generate_double_vandermonde_correctness_cases(global_seed=2027)
    seed_2028 = generate_double_vandermonde_correctness_cases(global_seed=2028)

    assert [case.case_id for case in seed_2027] == [case.case_id for case in seed_2028]
    assert [case.case_seed for case in seed_2027] != [
        case.case_seed for case in seed_2028
    ]
    assert any(
        not np.array_equal(left.true_b, right.true_b)
        or not np.array_equal(left.true_c, right.true_c)
        or not np.array_equal(left.true_Gamma, right.true_Gamma)
        for left, right in zip(seed_2027, seed_2028)
    )


def test_all_cases_have_valid_nodes_gamma_and_support() -> None:
    for case in generate_double_vandermonde_correctness_cases():
        assert case.global_seed == 2027
        assert case.degree in (3, 4, 5)
        assert case.true_b.shape == (case.true_m,)
        assert case.true_c.shape == (case.true_n,)
        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert len(case.true_support) == case.true_nnz
        assert len(set(case.true_support)) == case.true_nnz

        support_from_gamma = {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0
        }
        assert support_from_gamma == set(case.true_support)
        assert {
            float(case.true_Gamma[p, q]) for p, q in case.true_support
        } <= WEIGHT_CHOICES

        for nodes in (case.true_b, case.true_c):
            if len(nodes) > 1:
                assert np.min(np.diff(np.sort(nodes))) >= 0.35


def test_structure_classes_obey_their_planted_constraints() -> None:
    cases = generate_double_vandermonde_correctness_cases()

    expected_specs = {
        "shared_b": Counter({(1, 2, 2): 2, (1, 3, 3): 1}),
        "shared_c": Counter({(2, 1, 2): 2, (3, 1, 3): 1}),
        "l_shape": Counter({(2, 2, 3): 3}),
        "fully_distinct": Counter({(2, 2, 2): 1, (3, 3, 3): 2}),
        "random_sparse": Counter(
            {(2, 3, 3): 1, (3, 2, 3): 1, (3, 3, 4): 1}
        ),
    }

    for degree in (3, 4, 5):
        for structure_class, expected in expected_specs.items():
            actual = Counter(
                (case.true_m, case.true_n, case.true_nnz)
                for case in cases
                if case.degree == degree
                and case.structure_class == structure_class
            )
            assert actual == expected

    for case in cases:
        support = set(case.true_support)
        active_rows = {p for p, _ in support}
        active_columns = {q for _, q in support}

        if case.structure_class == "shared_b":
            assert active_rows == {0}
            assert active_columns == set(range(case.true_n))
        elif case.structure_class == "shared_c":
            assert active_rows == set(range(case.true_m))
            assert active_columns == {0}
        elif case.structure_class == "l_shape":
            assert len(support) == 3
            assert support < {(0, 0), (0, 1), (1, 0), (1, 1)}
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
        elif case.structure_class == "random_sparse":
            assert active_rows == set(range(case.true_m))
            assert active_columns == set(range(case.true_n))


def test_polynomial_matches_true_double_vandermonde_parameters() -> None:
    for case in generate_double_vandermonde_correctness_cases():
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
            rtol=1e-13,
            atol=1e-13,
        )


def test_benchmark_runner_records_a_successful_held_out_case() -> None:
    case = next(
        case
        for case in generate_double_vandermonde_correctness_cases()
        if case.degree == 3
        and case.structure_class == "shared_b"
        and case.true_n == 2
    )

    result = benchmark_double_vandermonde_case(
        case,
        max_m=2,
        max_n=2,
    )

    assert isinstance(result, DoubleVandermondeBenchmarkResult)
    assert result.case_id == case.case_id
    assert result.structure_class == case.structure_class
    assert (result.true_m, result.true_n, result.true_nnz) == (1, 2, 2)
    assert result.success
    assert (result.selected_m, result.selected_n) == (1, 2)
    assert result.recovered_nnz == 2
    assert result.moment_residual is not None
    assert result.moment_residual < 1e-8
    assert result.polynomial_residual is not None
    assert result.polynomial_residual < 1e-8
    assert result.runtime_seconds >= 0.0
    assert result.successful_grid_count >= 1
    assert result.failure_reason is None
    assert result.rank_lower_bound == 2
    assert result.rank_gap == 0
    assert result.certified_optimal


def test_benchmark_runner_maps_solver_fields_and_counts_successful_grids(
    monkeypatch,
) -> None:
    case = next(
        case
        for case in generate_double_vandermonde_correctness_cases()
        if case.structure_class == "random_sparse"
        and (case.true_m, case.true_n) == (2, 3)
    )
    captured: dict[str, object] = {}
    fake_result = SimpleNamespace(
        selected_m=2,
        selected_n=3,
        nnz=3,
        success=True,
        residual_norm=2.5e-12,
        polynomial_residual=4.0e-13,
        message="synthetic success",
        b=case.true_b.copy(),
        c=case.true_c.copy(),
        Gamma=case.true_Gamma.copy(),
        grid_history=(
            {"success": False},
            {"success": True},
            {"success": True},
        ),
    )

    def fake_solver(poly, **kwargs):
        captured["poly"] = poly
        captured.update(kwargs)
        return fake_result

    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        fake_solver,
    )

    result = benchmark_double_vandermonde_case(case)

    assert captured == {
        "poly": case.polynomial,
        "max_m": 3,
        "max_n": 3,
        "n_starts": 8,
        "seed": case.case_seed,
        "init_scale": 1.0,
        "residual_tol": 1e-8,
        "optimizer_gtol": 1e-8,
    }
    assert (result.selected_m, result.selected_n) == (2, 3)
    assert result.recovered_nnz == 3
    assert result.moment_residual == 2.5e-12
    assert result.polynomial_residual == 4.0e-13
    assert result.successful_grid_count == 2
    assert result.message == "synthetic success"
    assert result.runtime_seconds >= 0.0
    assert result.support_recovery_evaluable
    assert result.support_recovered is True
    assert result.rank_lower_bound is not None
    assert result.rank_gap == result.recovered_nnz - result.rank_lower_bound
    assert result.certified_optimal == (result.rank_gap == 0)


def test_benchmark_runner_passes_precomputed_lower_bound_when_guided(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_correctness_cases()[0]
    captured: dict[str, object] = {}
    fake_result = SimpleNamespace(
        selected_m=case.true_m,
        selected_n=case.true_n,
        nnz=case.true_nnz,
        success=True,
        residual_norm=1e-12,
        polynomial_residual=1e-13,
        message="guided success",
        b=case.true_b.copy(),
        c=case.true_c.copy(),
        Gamma=case.true_Gamma.copy(),
        grid_history=({"success": True},),
    )

    def fake_solver(poly, **kwargs):
        captured["poly"] = poly
        captured.update(kwargs)
        return fake_result

    monkeypatch.setattr(
        benchmark_module,
        "_safe_catalecticant_rank_lower_bound",
        lambda poly: case.true_nnz,
    )
    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        fake_solver,
    )

    result = benchmark_double_vandermonde_case(
        case,
        catalecticant_guided_pruning=True,
    )

    assert captured["poly"] is case.polynomial
    assert captured["rank_lower_bound"] == case.true_nnz
    assert captured["catalecticant_guided_pruning"] is True
    assert result.success
    assert result.certified_optimal
    assert result.diagnostic_rank_lower_bound == case.true_nnz
    assert result.rank_lower_bound == case.true_nnz


def test_benchmark_runner_keeps_noisy_catalecticant_bound_diagnostic_only(
    monkeypatch,
) -> None:
    case = replace(
        generate_double_vandermonde_correctness_cases()[0],
        evaluation_denominator_class="noisy_non_exact_boundary",
        noise_multiplier=1.0,
        target_noise_norm=1e-8,
        coefficient_noise_norm=1e-8,
        clean_reference_available=True,
        exact_planted_decomposition=False,
    )
    captured: dict[str, object] = {}
    fake_result = SimpleNamespace(
        selected_m=case.true_m,
        selected_n=case.true_n,
        nnz=case.true_nnz,
        success=True,
        residual_norm=1e-12,
        polynomial_residual=1e-13,
        message="noisy diagnostic success",
        b=case.true_b.copy(),
        c=case.true_c.copy(),
        Gamma=case.true_Gamma.copy(),
        grid_history=({"success": True},),
    )

    def fake_solver(poly, **kwargs):
        captured["poly"] = poly
        captured.update(kwargs)
        return fake_result

    monkeypatch.setattr(
        benchmark_module,
        "_safe_catalecticant_rank_lower_bound",
        lambda poly: 99,
    )
    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        fake_solver,
    )

    result = benchmark_double_vandermonde_case(
        case,
        catalecticant_guided_pruning=True,
        adaptive_multistart=True,
    )

    assert captured["rank_lower_bound"] is None
    assert captured["catalecticant_guided_pruning"] is True
    assert captured["adaptive_multistart"] is True
    assert result.rank_lower_bound == 99
    assert result.diagnostic_rank_lower_bound == 99
    assert not result.support_recovery_evaluable
    assert result.support_recovered is None
    assert result.noise_multiplier == case.noise_multiplier
    assert result.target_noise_norm == case.target_noise_norm
    assert result.coefficient_noise_norm == case.coefficient_noise_norm
    assert result.clean_reference_available is True
    assert result.exact_planted_decomposition is False


def test_benchmark_runner_passes_lower_bound_to_adaptive_multistart(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_correctness_cases()[0]
    captured: dict[str, object] = {}
    fake_result = SimpleNamespace(
        selected_m=case.true_m,
        selected_n=case.true_n,
        nnz=case.true_nnz,
        success=True,
        residual_norm=1e-12,
        polynomial_residual=1e-13,
        message="adaptive success",
        b=case.true_b.copy(),
        c=case.true_c.copy(),
        Gamma=case.true_Gamma.copy(),
        grid_history=({"success": True},),
    )

    def fake_solver(poly, **kwargs):
        captured["poly"] = poly
        captured.update(kwargs)
        return fake_result

    monkeypatch.setattr(
        benchmark_module,
        "_safe_catalecticant_rank_lower_bound",
        lambda poly: case.true_nnz,
    )
    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        fake_solver,
    )

    result = benchmark_double_vandermonde_case(
        case,
        adaptive_multistart=True,
    )

    assert captured["poly"] is case.polynomial
    assert captured["rank_lower_bound"] == case.true_nnz
    assert captured["adaptive_multistart"] is True
    assert "catalecticant_guided_pruning" not in captured
    assert result.success
    assert result.certified_optimal


def test_benchmark_runner_converts_solver_exception_to_failure(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_correctness_cases()[0]

    def failing_solver(*args, **kwargs):
        raise RuntimeError("simulated auto-mn failure")

    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        failing_solver,
    )

    result = benchmark_double_vandermonde_case(case)

    assert isinstance(result, DoubleVandermondeBenchmarkResult)
    assert not result.success
    assert result.selected_m is None
    assert result.selected_n is None
    assert result.recovered_nnz is None
    assert result.moment_residual is None
    assert result.polynomial_residual is None
    assert result.successful_grid_count == 0
    assert result.runtime_seconds >= 0.0
    assert result.message == "The auto-mn solver raised an exception."
    assert result.failure_reason == "RuntimeError: simulated auto-mn failure"
    assert not result.support_recovery_evaluable
    assert result.support_recovered is None
    assert result.node_match_error is None
    assert result.weight_match_error is None
    assert result.rank_lower_bound is not None
    assert result.rank_gap is None
    assert not result.certified_optimal


def _run_with_recovered_parameters(
    monkeypatch,
    case: DoubleVandermondeBenchmarkCase,
    *,
    selected_m: int,
    selected_n: int,
    b: np.ndarray,
    c: np.ndarray,
    Gamma: np.ndarray,
) -> DoubleVandermondeBenchmarkResult:
    fake_result = SimpleNamespace(
        selected_m=selected_m,
        selected_n=selected_n,
        nnz=int(np.count_nonzero(Gamma)),
        success=True,
        residual_norm=0.0,
        polynomial_residual=0.0,
        message="synthetic structural comparison",
        b=np.asarray(b),
        c=np.asarray(c),
        Gamma=np.asarray(Gamma),
        grid_history=({"success": True},),
    )
    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        lambda *args, **kwargs: fake_result,
    )
    return benchmark_double_vandermonde_case(case)


def test_rank_gap_can_be_positive_without_changing_solver_success(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_correctness_cases()[0]
    monkeypatch.setattr(
        benchmark_module,
        "catalecticant_rank_lower_bound",
        lambda poly: (1, {0: 1}),
    )

    result = _run_with_recovered_parameters(
        monkeypatch,
        case,
        selected_m=case.true_m,
        selected_n=case.true_n,
        b=case.true_b,
        c=case.true_c,
        Gamma=case.true_Gamma,
    )

    assert result.success
    assert result.recovered_nnz == 2
    assert result.rank_lower_bound == 1
    assert result.rank_gap == 1
    assert not result.certified_optimal


def test_lower_bound_failure_is_unevaluable_without_failing_solver(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_correctness_cases()[0]

    def unavailable_lower_bound(poly):
        raise RuntimeError("simulated lower-bound failure")

    monkeypatch.setattr(
        benchmark_module,
        "catalecticant_rank_lower_bound",
        unavailable_lower_bound,
    )

    result = _run_with_recovered_parameters(
        monkeypatch,
        case,
        selected_m=case.true_m,
        selected_n=case.true_n,
        b=case.true_b,
        c=case.true_c,
        Gamma=case.true_Gamma,
    )

    assert result.success
    assert result.rank_lower_bound is None
    assert result.rank_gap is None
    assert not result.certified_optimal


def test_support_recovery_metrics_accept_exact_parameters(monkeypatch) -> None:
    case = next(
        case
        for case in generate_double_vandermonde_correctness_cases()
        if case.structure_class == "l_shape" and case.degree == 3
    )

    result = _run_with_recovered_parameters(
        monkeypatch,
        case,
        selected_m=case.true_m,
        selected_n=case.true_n,
        b=case.true_b,
        c=case.true_c,
        Gamma=case.true_Gamma,
    )

    assert result.success
    assert result.support_recovery_evaluable
    assert result.support_recovered is True
    assert result.node_match_error == 0.0
    assert result.weight_match_error == 0.0


def test_support_recovery_metrics_are_invariant_to_b_c_permutations(
    monkeypatch,
) -> None:
    case = next(
        case
        for case in generate_double_vandermonde_correctness_cases()
        if case.structure_class == "l_shape" and case.degree == 3
    )
    b_order = np.asarray([1, 0])
    c_order = np.asarray([1, 0])

    result = _run_with_recovered_parameters(
        monkeypatch,
        case,
        selected_m=case.true_m,
        selected_n=case.true_n,
        b=case.true_b[b_order],
        c=case.true_c[c_order],
        Gamma=case.true_Gamma[np.ix_(b_order, c_order)],
    )

    assert result.support_recovery_evaluable
    assert result.support_recovered is True
    assert result.node_match_error == 0.0
    assert result.weight_match_error == 0.0


def test_support_recovery_metrics_detect_wrong_support(monkeypatch) -> None:
    case = next(
        case
        for case in generate_double_vandermonde_correctness_cases()
        if case.structure_class == "l_shape" and case.degree == 3
    )
    wrong_gamma = case.true_Gamma.copy()
    active = next(iter(case.true_support))
    missing = next(
        (p, q)
        for p in range(case.true_m)
        for q in range(case.true_n)
        if (p, q) not in case.true_support
    )
    wrong_gamma[active] = 0.0
    wrong_gamma[missing] = 1.0

    result = _run_with_recovered_parameters(
        monkeypatch,
        case,
        selected_m=case.true_m,
        selected_n=case.true_n,
        b=case.true_b,
        c=case.true_c,
        Gamma=wrong_gamma,
    )

    assert result.success
    assert result.support_recovery_evaluable
    assert result.support_recovered is False
    assert result.node_match_error == 0.0
    assert result.weight_match_error is not None
    assert result.weight_match_error > 0.0


def test_support_recovery_metrics_leave_incompatible_grid_unevaluated(
    monkeypatch,
) -> None:
    case = generate_double_vandermonde_correctness_cases()[0]
    recovered_b = np.append(case.true_b, 3.0)
    recovered_gamma = np.zeros((case.true_m + 1, case.true_n))

    result = _run_with_recovered_parameters(
        monkeypatch,
        case,
        selected_m=case.true_m + 1,
        selected_n=case.true_n,
        b=recovered_b,
        c=case.true_c,
        Gamma=recovered_gamma,
    )

    assert result.success
    assert not result.support_recovery_evaluable
    assert result.support_recovered is None
    assert result.node_match_error is None
    assert result.weight_match_error is None


def _summary_result(
    case: DoubleVandermondeBenchmarkCase,
    *,
    success: bool,
    selected_m: int | None,
    selected_n: int | None,
    recovered_nnz: int | None,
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
        selected_m=selected_m,
        selected_n=selected_n,
        recovered_nnz=recovered_nnz,
        success=success,
        moment_residual=moment_residual,
        polynomial_residual=polynomial_residual,
        runtime_seconds=runtime,
        successful_grid_count=1 if success else 0,
        support_recovery_evaluable=support_evaluable,
        support_recovered=support_recovered,
        node_match_error=0.0 if support_evaluable else None,
        weight_match_error=0.0 if support_recovered else None,
        message="synthetic summary result",
        failure_reason=None if success else "synthetic failure",
        rank_lower_bound=rank_lower_bound,
        rank_gap=rank_gap,
        certified_optimal=rank_gap == 0 if rank_gap is not None else False,
    )


def test_batch_runner_continues_after_single_case_runner_failure(
    monkeypatch,
) -> None:
    cases = generate_double_vandermonde_correctness_cases()[:3]
    visited: list[str] = []

    def fake_single_case_runner(case, **kwargs):
        visited.append(case.case_id)
        if case is cases[1]:
            raise RuntimeError("simulated batch-local failure")
        return _summary_result(
            case,
            success=True,
            selected_m=case.true_m,
            selected_n=case.true_n,
            recovered_nnz=case.true_nnz,
            support_evaluable=True,
            support_recovered=True,
            moment_residual=0.0,
            polynomial_residual=0.0,
            runtime=0.1,
        )

    monkeypatch.setattr(
        benchmark_module,
        "benchmark_double_vandermonde_case",
        fake_single_case_runner,
    )

    results = run_double_vandermonde_correctness_benchmark(cases)

    assert visited == [case.case_id for case in cases]
    assert [result.case_id for result in results] == visited
    assert [result.success for result in results] == [True, False, True]
    assert results[1].failure_reason == (
        "RuntimeError: simulated batch-local failure"
    )
    assert results[1].runtime_seconds >= 0.0


def test_correctness_summary_counts_rates_residuals_and_runtime() -> None:
    cases = generate_double_vandermonde_correctness_cases()
    shared_b_cases = [case for case in cases if case.structure_class == "shared_b"]
    l_shape_case = next(
        case for case in cases if case.structure_class == "l_shape"
    )
    results = [
        _summary_result(
            shared_b_cases[0],
            success=True,
            selected_m=shared_b_cases[0].true_m,
            selected_n=shared_b_cases[0].true_n,
            recovered_nnz=shared_b_cases[0].true_nnz,
            support_evaluable=True,
            support_recovered=True,
            moment_residual=1.0,
            polynomial_residual=2.0,
            runtime=1.0,
        ),
        _summary_result(
            shared_b_cases[1],
            success=False,
            selected_m=2,
            selected_n=2,
            recovered_nnz=1,
            support_evaluable=True,
            support_recovered=False,
            moment_residual=3.0,
            polynomial_residual=4.0,
            runtime=3.0,
        ),
        _summary_result(
            l_shape_case,
            success=True,
            selected_m=l_shape_case.true_m,
            selected_n=l_shape_case.true_n,
            recovered_nnz=l_shape_case.true_nnz,
            support_evaluable=False,
            support_recovered=None,
            moment_residual=2.0,
            polynomial_residual=3.0,
            runtime=2.0,
        ),
    ]

    summary = summarize_double_vandermonde_correctness_benchmark(results)

    assert summary["total"] == 3
    assert summary["success_count"] == 2
    assert summary["success_rate"] == pytest.approx(2 / 3)
    assert summary["by_structure_class"] == {
        "l_shape": {"total": 1, "success_count": 1, "success_rate": 1.0},
        "shared_b": {"total": 2, "success_count": 1, "success_rate": 0.5},
    }
    assert summary["selected_grid_match_count"] == 2
    assert summary["selected_grid_match_rate"] == pytest.approx(2 / 3)
    assert summary["recovered_nnz_match_count"] == 2
    assert summary["recovered_nnz_match_rate"] == pytest.approx(2 / 3)
    assert summary["support_recovery_evaluable_count"] == 2
    assert summary["support_recovery_success_count"] == 1
    assert summary["support_recovery_success_rate"] == 0.5
    assert summary["median_moment_residual"] == 2.0
    assert summary["max_moment_residual"] == 3.0
    assert summary["median_polynomial_residual"] == 3.0
    assert summary["max_polynomial_residual"] == 4.0
    assert summary["total_runtime_seconds"] == 6.0
    assert summary["median_runtime_seconds"] == 2.0
    assert summary["rank_lower_bound_evaluable_count"] == 0
    assert summary["rank_gap_evaluable_count"] == 0
    assert summary["certified_optimal_count"] == 0
    assert summary["certified_optimal_rate"] is None
    assert summary["rank_gap_zero_count"] == 0
    assert summary["rank_gap_zero_rate"] is None
    assert summary["rank_gap_one_count"] == 0
    assert summary["rank_gap_two_plus_count"] == 0
    assert summary["median_rank_gap"] is None
    assert summary["max_rank_gap"] is None


def test_correctness_summary_reports_rank_gap_distribution_by_degree() -> None:
    cases = generate_double_vandermonde_correctness_cases()[:4]
    gaps = (0, 1, 2, None)
    results = [
        _summary_result(
            case,
            success=gap is not None,
            selected_m=case.true_m,
            selected_n=case.true_n,
            recovered_nnz=(2 + gap) if gap is not None else None,
            support_evaluable=False,
            support_recovered=None,
            moment_residual=0.0 if gap is not None else None,
            polynomial_residual=0.0 if gap is not None else None,
            runtime=0.1,
            rank_lower_bound=2,
            rank_gap=gap,
        )
        for case, gap in zip(cases, gaps)
    ]

    summary = summarize_double_vandermonde_correctness_benchmark(results)

    assert summary["rank_lower_bound_evaluable_count"] == 4
    assert summary["rank_gap_evaluable_count"] == 3
    assert summary["certified_optimal_count"] == 1
    assert summary["certified_optimal_rate"] == pytest.approx(1 / 3)
    assert summary["rank_gap_zero_count"] == 1
    assert summary["rank_gap_zero_rate"] == pytest.approx(1 / 3)
    assert summary["rank_gap_one_count"] == 1
    assert summary["rank_gap_two_plus_count"] == 1
    assert summary["median_rank_gap"] == 1.0
    assert summary["max_rank_gap"] == 2
    assert summary["by_degree"][3]["rank_gap_zero_count"] == 1


def test_correctness_summary_handles_no_evaluable_support_denominator() -> None:
    cases = generate_double_vandermonde_correctness_cases()[:2]
    results = [
        _summary_result(
            case,
            success=True,
            selected_m=case.true_m,
            selected_n=case.true_n,
            recovered_nnz=case.true_nnz,
            support_evaluable=False,
            support_recovered=None,
            moment_residual=0.0,
            polynomial_residual=0.0,
            runtime=0.1,
        )
        for case in cases
    ]

    summary = summarize_double_vandermonde_correctness_benchmark(results)

    assert summary["support_recovery_evaluable_count"] == 0
    assert summary["support_recovery_success_count"] == 0
    assert summary["support_recovery_success_rate"] is None
