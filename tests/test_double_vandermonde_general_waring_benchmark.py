"""Targeted runner tests for the 30-case general-Waring pilot."""

import csv
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    benchmark_double_vandermonde_case,
    generate_general_waring_pilot_benchmark_cases,
    summarize_general_waring_pilot_benchmark,
)


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_cli():
    path = EXAMPLES_DIR / "run_double_vandermonde_benchmark.py"
    spec = importlib.util.spec_from_file_location("general_waring_pilot_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _mock_result(
    case,
    *,
    recovered_nnz=None,
    success=True,
    selected_m=None,
    selected_n=None,
):
    recovered_nnz = (
        case.planted_term_count if recovered_nnz is None else recovered_nnz
    )
    selected_m = case.true_m if selected_m is None else selected_m
    selected_n = case.true_n if selected_n is None else selected_n
    lower_bound = recovered_nnz if success else None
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
        moment_residual=1e-12 if success else 1e-4,
        polynomial_residual=2e-13 if success else 2e-4,
        runtime_seconds=0.25,
        successful_grid_count=1 if success else 0,
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message="mock success" if success else "mock failure",
        failure_reason=None if success else "mock failure",
        difficulty_class=case.difficulty_class,
        rank_lower_bound=lower_bound,
        rank_gap=0 if success else None,
        certified_optimal=success,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
        selected_grid_matches_matching_grid=(
            selected_m == case.planted_term_count
            and selected_n == case.planted_term_count
        ),
    )


def test_general_pilot_adapter_preserves_manifest_and_matching_grid_metadata():
    cases = generate_general_waring_pilot_benchmark_cases(global_seed=2060)

    assert len(cases) == 30
    assert [case.case_id for case in cases] == [
        case.case_id
        for case in generate_general_waring_pilot_benchmark_cases(global_seed=2060)
    ]
    for case in cases:
        count = case.planted_term_count
        assert count is not None
        assert case.structure_class == "general_waring"
        assert case.chart_compatible is True
        assert (case.search_max_m, case.search_max_n) == (count, count)
        assert (case.true_m, case.true_n, case.true_nnz) == (
            count,
            count,
            count,
        )
        np.testing.assert_array_equal(
            case.true_support, tuple((index, index) for index in range(count))
        )
        np.testing.assert_allclose(case.true_Gamma, np.diag(np.diag(case.true_Gamma)))

    result_fields = {field.name for field in fields(DoubleVandermondeBenchmarkResult)}
    assert "planted_term_count" in result_fields
    assert "true_rank" not in result_fields


def test_general_case_runner_uses_case_seed_and_requested_search_bound(monkeypatch):
    case = generate_general_waring_pilot_benchmark_cases()[7]
    captured = {}

    def fake_solver(poly, **kwargs):
        captured["poly"] = poly
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            success=True,
            selected_m=case.true_m,
            selected_n=case.true_n,
            nnz=case.true_nnz,
            b=case.true_b.copy(),
            c=case.true_c.copy(),
            Gamma=case.true_Gamma.copy(),
            support=case.true_support,
            residual_norm=1e-12,
            polynomial_residual=2e-13,
            grid_history=[{"success": True}],
            message="mock success",
        )

    monkeypatch.setattr(
        benchmark_module, "_safe_catalecticant_rank_lower_bound", lambda poly: 2
    )
    monkeypatch.setattr(
        benchmark_module, "solve_double_vandermonde_auto_mn", fake_solver
    )

    result = benchmark_double_vandermonde_case(
        case,
        max_m=case.search_max_m,
        max_n=case.search_max_n,
        n_starts=8,
        residual_tol=1e-8,
        catalecticant_guided_pruning=True,
        adaptive_multistart=True,
    )

    assert captured["poly"] is case.polynomial
    assert captured["kwargs"] == {
        "max_m": case.planted_term_count,
        "max_n": case.planted_term_count,
        "n_starts": 8,
        "seed": case.case_seed,
        "init_scale": 1.0,
        "residual_tol": 1e-8,
        "optimizer_gtol": 1e-8,
        "rank_lower_bound": 2,
        "catalecticant_guided_pruning": True,
        "adaptive_multistart": True,
    }
    assert result.planted_term_count == case.planted_term_count
    assert result.selected_grid_matches_matching_grid is True


def test_general_summary_classifies_recovered_nnz_without_claiming_true_rank():
    cases = generate_general_waring_pilot_benchmark_cases()[:3]
    planted = cases[0].planted_term_count
    assert planted == 1
    results = [
        _mock_result(cases[0], recovered_nnz=planted),
        _mock_result(
            cases[1],
            recovered_nnz=cases[1].planted_term_count - 1,
            selected_m=1,
            selected_n=1,
        ),
        _mock_result(
            cases[2], recovered_nnz=cases[2].planted_term_count + 1
        ),
    ]

    summary = summarize_general_waring_pilot_benchmark(results)
    comparison = summary["recovered_nnz_vs_planted_term_count"]
    assert summary["total_cases"] == 3
    assert summary["success_count"] == 3
    assert comparison == {
        "evaluable_count": 3,
        "recovered_lt_planted": 1,
        "recovered_eq_planted": 1,
        "recovered_gt_planted": 1,
    }
    assert set(summary["by_degree"])
    assert set(summary["by_planted_term_count"])
    assert set(summary["by_difficulty"])
    assert "true_rank" not in summary


def test_general_cli_uses_defaults_case_bounds_and_writes_metadata(
    tmp_path, monkeypatch
):
    cli = _load_cli()
    cases = generate_general_waring_pilot_benchmark_cases()[:2]
    captured = {}

    def fake_generate(global_seed):
        captured["global_seed"] = global_seed
        return cases

    def fake_batch(manifest, **kwargs):
        case = list(manifest)[0]
        captured.setdefault("bounds", []).append((kwargs["max_m"], kwargs["max_n"]))
        return [_mock_result(case)]

    monkeypatch.setattr(
        cli, "generate_general_waring_pilot_benchmark_cases", fake_generate
    )
    monkeypatch.setattr(cli, "run_double_vandermonde_stability_benchmark", fake_batch)

    assert cli.main(
        [
            "--benchmark",
            "general_waring_pilot_v1",
            "--limit",
            "2",
            "--catalecticant-guided-pruning",
            "--adaptive-multistart",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0

    assert captured["global_seed"] == 2060
    assert captured["bounds"] == [
        (case.search_max_m, case.search_max_n) for case in cases
    ]
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    with (tmp_path / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert config["benchmark"] == "general_waring_pilot_v1"
    assert config["global_seed"] == 2060
    assert config["search_bound_policy"] == "case_metadata"
    assert summary["total_cases"] == 2
    assert len(rows) == 2
    assert rows[0]["planted_term_count"] == str(cases[0].planted_term_count)
    assert rows[0]["chart_compatible"] == "True"
    assert rows[0]["selected_grid_matches_matching_grid"] == "True"


def test_general_resume_config_rejects_a_different_benchmark(tmp_path):
    cli = _load_cli()
    config_path = tmp_path / "config.json"
    current = {
        key: None for key in cli._RESUME_CONFIG_KEYS
    }
    current.update(
        benchmark="general_waring_pilot_v1",
        case_count=30,
        global_seed=2060,
        max_m=4,
        max_n=4,
        n_starts=8,
        catalecticant_guided_pruning=True,
        adaptive_multistart=True,
        residual_tol=1e-8,
        search_bound_policy="case_metadata",
        solver_seed_policy="case_seed",
    )
    stored = dict(current, benchmark="stability")
    config_path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(ValueError, match="benchmark"):
        cli._validate_resume_config(current, config_path)


def test_grouped_csv_reader_accepts_schema_before_general_metadata(tmp_path):
    cli = _load_cli()
    case = generate_general_waring_pilot_benchmark_cases()[0]
    result = _mock_result(case)
    path = tmp_path / "results.csv"
    omitted = {
        "planted_term_count",
        "chart_compatible",
        "selected_grid_matches_matching_grid",
    }
    columns = [
        field.name
        for field in fields(DoubleVandermondeBenchmarkResult)
        if field.name not in omitted
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(
            {
                column: cli._csv_value(getattr(result, column))
                for column in columns
            }
        )

    loaded = cli._read_results_csv(path)
    assert len(loaded) == 1
    assert loaded[0].case_id == case.case_id
    assert loaded[0].planted_term_count is None
    assert loaded[0].chart_compatible is None
    assert loaded[0].selected_grid_matches_matching_grid is None


def test_parallel_checkpoint_returns_canonical_manifest_order(tmp_path, monkeypatch):
    cli = _load_cli()
    cases = generate_general_waring_pilot_benchmark_cases()[:4]

    monkeypatch.setattr(
        cli,
        "_run_stability_case_worker",
        lambda case, *args: _mock_result(case),
    )
    results = cli._run_resumable_stability_benchmark(
        cases,
        results_path=tmp_path / "results.csv",
        max_m=4,
        max_n=4,
        n_starts=8,
        residual_tol=1e-8,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        use_case_search_bounds=True,
        workers=2,
        executor_factory=ThreadPoolExecutor,
    )

    assert [result.case_id for result in results] == [case.case_id for case in cases]
    with (tmp_path / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == [case.case_id for case in cases]
