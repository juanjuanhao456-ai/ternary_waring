"""Targeted invariants for the mixed5000-v1 G1 generator and pilot."""

from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    generate_general_waring_large_v1_pilot_benchmark_cases,
)
from ternary_waring.double_vandermonde_sparse.general_waring_large_v1_cases import (
    generate_general_waring_large_v1_cases,
    select_general_waring_large_v1_pilot_cases,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)


EXPECTED_DEGREE_R = {
    (3, 1): 30,
    (3, 2): 50,
    (3, 3): 60,
    (3, 4): 60,
    (5, 1): 30,
    (5, 2): 50,
    (5, 3): 75,
    (5, 4): 95,
    (8, 1): 30,
    (8, 2): 60,
    (8, 3): 90,
    (8, 4): 120,
    (12, 1): 30,
    (12, 2): 70,
    (12, 3): 105,
    (12, 4): 145,
    (15, 1): 30,
    (15, 2): 70,
    (15, 3): 120,
    (15, 4): 180,
}
EXPECTED_DIFFICULTY = {
    "normal": 590,
    "closer_linear_forms": 543,
    "weight_imbalance": 367,
}
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def cases():
    return generate_general_waring_large_v1_cases(global_seed=2050)


def _load_cli():
    path = EXAMPLES_DIR / "run_double_vandermonde_benchmark.py"
    spec = importlib.util.spec_from_file_location("g1_large_pilot_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _mock_result(case):
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=case.true_m,
        selected_n=case.true_n,
        recovered_nnz=case.true_nnz,
        success=True,
        moment_residual=1e-12,
        polynomial_residual=2e-12,
        runtime_seconds=0.1,
        successful_grid_count=1,
        support_recovery_evaluable=True,
        support_recovered=True,
        node_match_error=0.0,
        weight_match_error=0.0,
        message="mock success",
        difficulty_class=case.difficulty_class,
        rank_lower_bound=case.true_nnz,
        rank_gap=0,
        certified_optimal=True,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=True,
        selected_grid_matches_matching_grid=True,
        initial_n_starts=8,
        retry_n_starts=16,
        first_stage_success=True,
        retry_executed=False,
        final_success=True,
        first_stage_runtime_seconds=0.1,
    )


def test_g1_manifest_has_exact_size_degree_rank_and_difficulty(cases):
    assert len(cases) == 1500
    assert Counter(
        (case.degree, case.planted_term_count) for case in cases
    ) == EXPECTED_DEGREE_R
    assert Counter(case.difficulty_class for case in cases) == EXPECTED_DIFFICULTY
    assert all(
        case.difficulty_class == "normal"
        for case in cases
        if case.planted_term_count == 1
    )


def test_g1_case_metadata_affine_normalization_and_search_bounds(cases):
    for case in cases:
        count = case.planted_term_count
        assert case.benchmark_family == "mixed5000_v1"
        assert case.benchmark_version == 1
        assert case.benchmark_layer == "G1"
        assert case.model_class == "general_representable"
        assert case.solver_evaluable is True
        assert case.chart_compatible is True
        assert np.all(np.abs(case.a_values) >= 0.25)
        assert (case.search_max_m, case.search_max_n) == (count, count)
        np.testing.assert_allclose(case.beta_values, case.b_values / case.a_values)
        np.testing.assert_allclose(case.gamma_values, case.c_values / case.a_values)
        np.testing.assert_allclose(
            case.affine_weight_values,
            case.lambda_values * np.power(case.a_values, case.degree),
        )
        assert len(np.unique(case.beta_values)) == count
        assert len(np.unique(case.gamma_values)) == count


def test_g1_case_ids_and_seeds_are_unique_and_deterministic(cases):
    repeated = generate_general_waring_large_v1_cases(global_seed=2050)
    changed = generate_general_waring_large_v1_cases(global_seed=2051)
    assert len({case.case_id for case in cases}) == 1500
    assert len({case.case_seed for case in cases}) == 1500
    assert [case.case_id for case in repeated] == [case.case_id for case in cases]
    assert [case.case_seed for case in repeated] == [case.case_seed for case in cases]
    for left, right in zip(cases, repeated, strict=True):
        np.testing.assert_array_equal(left.a_values, right.a_values)
        np.testing.assert_array_equal(left.b_values, right.b_values)
        np.testing.assert_array_equal(left.c_values, right.c_values)
        np.testing.assert_array_equal(left.lambda_values, right.lambda_values)
        np.testing.assert_array_equal(
            left.polynomial.normalized_vector(),
            right.polynomial.normalized_vector(),
        )
    assert any(
        left.case_seed != right.case_seed
        and not np.array_equal(left.a_values, right.a_values)
        for left, right in zip(cases, changed, strict=True)
    )


def test_g1_polynomials_match_the_matching_diagonal_representation(cases):
    for case in cases:
        reconstructed, indices = moments_from_parameters(
            case.degree,
            case.beta_values,
            case.gamma_values,
            np.diag(case.affine_weight_values),
        )
        target, target_indices = polynomial_to_moment_vector(case.polynomial)
        assert indices == target_indices
        assert np.linalg.norm(reconstructed - target) < 1e-10


def test_pilot60_has_exact_coverage_and_stress_allocation(cases):
    pilot = select_general_waring_large_v1_pilot_cases(cases)
    counts = Counter(
        (case.degree, case.planted_term_count, case.difficulty_class)
        for case in pilot
    )
    assert len(pilot) == 60
    for degree in (3, 5, 8, 12, 15):
        assert counts[(degree, 1, "normal")] == 1
        for planted_term_count in (2, 3, 4):
            for difficulty in (
                "normal",
                "closer_linear_forms",
                "weight_imbalance",
            ):
                assert counts[(degree, planted_term_count, difficulty)] >= 1

    for degree in (3, 5, 8):
        assert counts[(degree, 4, "closer_linear_forms")] == 2
    assert counts[(12, 4, "closer_linear_forms")] == 3
    assert counts[(15, 4, "closer_linear_forms")] == 3
    assert counts[(12, 4, "weight_imbalance")] == 2
    assert counts[(15, 4, "weight_imbalance")] == 2
    assert counts[(15, 3, "closer_linear_forms")] == 2


def test_pilot_selection_is_independent_of_manifest_iteration_order(cases):
    forward = select_general_waring_large_v1_pilot_cases(cases)
    reverse = select_general_waring_large_v1_pilot_cases(list(reversed(cases)))
    assert {case.case_id for case in forward} == {case.case_id for case in reverse}


def test_benchmark_adapter_returns_only_the_pilot_with_matching_metadata():
    pilot = generate_general_waring_large_v1_pilot_benchmark_cases(2050)
    assert len(pilot) == 60
    assert all(case.structure_class == "general_waring" for case in pilot)
    assert all(case.benchmark_layer == "G1" for case in pilot)
    assert all(
        (case.search_max_m, case.search_max_n)
        == (case.planted_term_count, case.planted_term_count)
        for case in pilot
    )


def test_general_waring_large_v1_pilot_cli_uses_recommended_options(
    tmp_path, monkeypatch
):
    cli = _load_cli()
    case = generate_general_waring_large_v1_pilot_benchmark_cases(2050)[0]
    result = _mock_result(case)
    captured = {}

    monkeypatch.setattr(
        cli,
        "generate_general_waring_large_v1_pilot_benchmark_cases",
        lambda global_seed: [case],
    )

    def fake_resumable(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        cli._atomic_write_results_csv([result], kwargs["results_path"])
        return [result]

    monkeypatch.setattr(cli, "_run_resumable_stability_benchmark", fake_resumable)
    assert cli.main(
        [
            "--benchmark",
            "general_waring_large_v1_pilot",
            "--n-starts",
            "8",
            "--retry-n-starts",
            "16",
            "--optimizer-gtol",
            "1e-12",
            "--catalecticant-guided-pruning",
            "--adaptive-multistart",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0

    assert captured["manifest"] == [case]
    assert captured["kwargs"]["retry_n_starts"] == 16
    assert captured["kwargs"]["optimizer_gtol"] == 1e-12
    assert captured["kwargs"]["catalecticant_guided_pruning"] is True
    assert captured["kwargs"]["adaptive_multistart"] is True
    assert captured["kwargs"]["use_case_search_bounds"] is True
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert config["benchmark"] == "general_waring_large_v1_pilot"
    assert config["global_seed"] == 2050
    assert summary["stage1_success_count"] == 1
    assert summary["retry_case_count"] == 0
    assert summary["final_success_count"] == 1
