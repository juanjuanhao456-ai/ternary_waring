"""Targeted tests for the baseline-native fair comparison benchmark."""

from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import ternary_waring.double_vandermonde_sparse.baseline_native_comparison as native
from ternary_waring.double_vandermonde_sparse.baseline_native_comparison import (
    SINGLE_CHART_OUT_OF_MODEL,
    BaselineNativeComparisonResult,
    BaselineNativeSolverMetrics,
    benchmark_baseline_native_comparison_case,
    generate_baseline_native_comparison_cases,
    summarize_baseline_native_comparison_benchmark,
)


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_native_manifest_has_locked_chart_distribution() -> None:
    cases = generate_baseline_native_comparison_cases()

    assert len(cases) == 27
    assert len({case.case_id for case in cases}) == 27
    assert Counter(case.chart or "none" for case in cases) == Counter(
        {"x": 20, "y": 4, "z": 2, "none": 1}
    )
    compatible = [
        case for case in cases if case.double_vandermonde_case_available
    ]
    unavailable = [
        case for case in cases if not case.double_vandermonde_case_available
    ]
    assert len(compatible) == 26
    assert len(unavailable) == 1
    assert unavailable[0].source_index == 12
    assert unavailable[0].availability_reason == SINGLE_CHART_OUT_OF_MODEL
    assert unavailable[0].transformed_polynomial is None


def test_chart_priority_requires_all_planted_factors_nonzero() -> None:
    cases = generate_baseline_native_comparison_cases()
    coordinate = {"x": 0, "y": 1, "z": 2}

    for case in cases:
        if case.chart is None:
            assert all(
                any(factor[index] == 0.0 for factor in case.planted_factors)
                for index in range(3)
            )
            continue
        selected = coordinate[case.chart]
        assert all(factor[selected] != 0.0 for factor in case.planted_factors)
        for earlier in ("x", "y", "z"):
            if earlier == case.chart:
                break
            assert any(
                factor[coordinate[earlier]] == 0.0
                for factor in case.planted_factors
            )


def test_compatible_case_passes_same_transformed_polynomial_to_both(
    monkeypatch,
) -> None:
    case = next(
        case
        for case in generate_baseline_native_comparison_cases()
        if case.chart == "y"
    )
    observed = []
    lower_bound_calls = []

    def fake_bound(poly):
        lower_bound_calls.append(poly)
        return 2, {0: 1, 1: 2}

    def fake_double(poly, **kwargs):
        observed.append(("double", poly, kwargs))
        return SimpleNamespace(
            success=True,
            nnz=2,
            polynomial_residual=1e-12,
            message="success",
        )

    def fake_baseline(poly, **kwargs):
        observed.append(("baseline", poly, kwargs))
        return SimpleNamespace(rank=2, residual=2e-12)

    monkeypatch.setattr(native, "catalecticant_rank_lower_bound", fake_bound)
    monkeypatch.setattr(native, "solve_double_vandermonde_auto_mn", fake_double)
    monkeypatch.setattr(native, "solve_waring", fake_baseline)

    result = benchmark_baseline_native_comparison_case(case)

    assert lower_bound_calls == [case.transformed_polynomial]
    assert [entry[0] for entry in observed] == ["double", "baseline"]
    assert all(entry[1] is case.transformed_polynomial for entry in observed)
    assert observed[0][2]["max_m"] == 3
    assert observed[0][2]["max_n"] == 3
    assert observed[0][2]["n_starts"] == 8
    assert observed[0][2]["residual_tol"] == 1e-8
    assert observed[1][2]["residual_tol"] == 1e-8
    assert result.double_vandermonde.success
    assert result.baseline.success


def test_out_of_model_runs_baseline_but_is_not_double_failure(
    monkeypatch,
) -> None:
    case = next(
        case
        for case in generate_baseline_native_comparison_cases()
        if not case.double_vandermonde_case_available
    )
    baseline_polynomials = []

    monkeypatch.setattr(
        native, "catalecticant_rank_lower_bound", lambda poly: (2, {})
    )

    def forbidden_double(*args, **kwargs):
        raise AssertionError("Double Vandermonde must not run")

    def fake_baseline(poly, **kwargs):
        baseline_polynomials.append(poly)
        return SimpleNamespace(rank=2, residual=1e-12)

    monkeypatch.setattr(native, "solve_double_vandermonde_auto_mn", forbidden_double)
    monkeypatch.setattr(native, "solve_waring", fake_baseline)

    result = benchmark_baseline_native_comparison_case(case)
    summary = summarize_baseline_native_comparison_benchmark([result])

    assert baseline_polynomials == [case.original_polynomial]
    assert not result.double_vandermonde.available
    assert not result.double_vandermonde.success
    assert result.double_vandermonde.failure_reason == SINGLE_CHART_OUT_OF_MODEL
    assert result.baseline.success
    assert summary["total_cases"] == 1
    assert summary["paired_evaluable_count"] == 0
    assert summary["out_of_model_count"] == 1
    assert summary["double_vandermonde"]["total"] == 0
    assert summary["double_vandermonde"]["success_rate"] is None
    assert summary["baseline"]["total"] == 0
    assert summary["baseline_all_cases"]["success_count"] == 1


def test_full_manifest_summary_uses_compatible_paired_denominator(
    monkeypatch,
) -> None:
    cases = generate_baseline_native_comparison_cases()
    monkeypatch.setattr(
        native, "catalecticant_rank_lower_bound", lambda poly: (1, {})
    )
    monkeypatch.setattr(
        native,
        "solve_double_vandermonde_auto_mn",
        lambda poly, **kwargs: SimpleNamespace(
            success=True,
            nnz=1,
            polynomial_residual=1e-12,
            message="success",
        ),
    )
    monkeypatch.setattr(
        native,
        "solve_waring",
        lambda poly, **kwargs: SimpleNamespace(rank=1, residual=2e-12),
    )

    results = [benchmark_baseline_native_comparison_case(case) for case in cases]
    summary = summarize_baseline_native_comparison_benchmark(results)

    assert summary["total_cases"] == 27
    assert summary["paired_evaluable_count"] == 26
    assert summary["out_of_model_count"] == 1
    assert summary["chart_counts"] == {"none": 1, "x": 20, "y": 4, "z": 2}
    assert summary["double_vandermonde"]["total"] == 26
    assert summary["double_vandermonde"]["success_count"] == 26
    assert summary["double_vandermonde"]["success_rate"] == 1.0
    assert summary["baseline"]["total"] == 26
    assert summary["baseline"]["success_count"] == 26
    assert summary["baseline_all_cases"]["total"] == 27
    assert summary["baseline_all_cases"]["success_count"] == 27
    assert summary["recovered_rank_difference_counts"] == {"0": 26}
    assert set(summary["by_degree"]) == {3, 4, 5}
    assert set(summary["by_rank"]) == {1, 2, 3}


def _metric(*, available=True, success=True, rank=2, residual=1e-12):
    return BaselineNativeSolverMetrics(
        available=available,
        success=success,
        recovered_rank=rank if success else None,
        polynomial_residual=residual if success else None,
        runtime_seconds=0.1 if available else 0.0,
        rank_gap=0 if success else None,
        certified_optimal=success,
        failure_reason=(
            None
            if success
            else (
                SINGLE_CHART_OUT_OF_MODEL
                if not available
                else "mock failure"
            )
        ),
    )


def _comparison_result(case):
    available = case.double_vandermonde_case_available
    return BaselineNativeComparisonResult(
        case_id=case.case_id,
        source_index=case.source_index,
        degree=case.degree,
        planted_rank=case.planted_rank,
        replicate=case.replicate,
        chart=case.chart,
        double_vandermonde_case_available=available,
        availability_reason=case.availability_reason,
        rank_lower_bound=case.planted_rank,
        lower_bound_evaluable=True,
        double_vandermonde=(
            _metric(rank=case.planted_rank)
            if available
            else _metric(available=False, success=False)
        ),
        baseline=_metric(rank=case.planted_rank),
    )


def test_baseline_native_cli_smoke_writes_results_and_summary(
    tmp_path, monkeypatch
) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_double_vandermonde_benchmark_native_test",
        EXAMPLES_DIR / "run_double_vandermonde_benchmark.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = generate_baseline_native_comparison_cases()
    cases = [manifest[0], manifest[12]]
    results = [_comparison_result(case) for case in cases]
    captured = {}

    monkeypatch.setattr(
        module,
        "generate_baseline_native_comparison_cases",
        lambda global_seed: cases,
    )

    def fake_runner(input_cases, **kwargs):
        captured["cases"] = list(input_cases)
        captured["kwargs"] = kwargs
        callback = kwargs["progress_callback"]
        for index, result in enumerate(results, start=1):
            callback(index, len(results), result)
        return results

    monkeypatch.setattr(
        module, "run_baseline_native_comparison_benchmark", fake_runner
    )
    monkeypatch.chdir(tmp_path)

    assert module.main(["--benchmark", "baseline_native_comparison"]) == 0

    output_dir = (
        tmp_path
        / "results"
        / "double_vandermonde_baseline_native_seed2026"
    )
    with (output_dir / "results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )

    assert captured["cases"] == cases
    assert captured["kwargs"]["max_m"] == 3
    assert captured["kwargs"]["max_n"] == 3
    assert captured["kwargs"]["n_starts"] == 8
    assert captured["kwargs"]["residual_tol"] == 1e-8
    assert len(rows) == 2
    assert rows[0]["double_vandermonde_case_available"] == "True"
    assert rows[0]["double_vandermonde_solver_available"] == "True"
    assert rows[1]["double_vandermonde_case_available"] == "False"
    assert rows[1]["double_vandermonde_solver_available"] == "False"
    assert rows[1]["availability_reason"] == SINGLE_CHART_OUT_OF_MODEL
    assert rows[1]["double_vandermonde_failure_reason"] == (
        SINGLE_CHART_OUT_OF_MODEL
    )
    assert summary["total_cases"] == 2
    assert summary["paired_evaluable_count"] == 1
    assert summary["out_of_model_count"] == 1
    assert summary["double_vandermonde"]["total"] == 1
    assert summary["double_vandermonde"]["success_count"] == 1
    assert config["benchmark"] == "baseline_native_comparison"
    assert config["global_seed"] == 2026
    assert config["degrees"] == [3, 4, 5]
    assert config["ranks"] == [1, 2, 3]
    assert config["samples_per_setting"] == 3
    assert config["chart_priority"] == ["x", "y", "z"]
    assert config["solver_seed_policy"] == "global_seed_plus_source_index"


def test_baseline_native_csv_schema_has_unique_availability_columns(
    tmp_path,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_double_vandermonde_benchmark_native_schema_test",
        EXAMPLES_DIR / "run_double_vandermonde_benchmark.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = generate_baseline_native_comparison_cases()
    output_path = tmp_path / "results.csv"

    module._write_baseline_native_results_csv(
        [_comparison_result(case) for case in cases], output_path
    )

    with output_path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.reader(handle))
    header = raw_rows[0]
    assert len(header) == len(set(header))
    assert "double_vandermonde_case_available" in header
    assert "double_vandermonde_solver_available" in header
    assert "baseline_solver_available" in header
    assert "double_vandermonde_available" not in header
    assert len(raw_rows) == 28
    assert all(len(row) == len(header) for row in raw_rows[1:])

    with output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out_of_model = next(
        row for row in rows if row["availability_reason"]
    )
    compatible = next(
        row for row in rows if not row["availability_reason"]
    )
    assert out_of_model["double_vandermonde_case_available"] == "False"
    assert out_of_model["double_vandermonde_solver_available"] == "False"
    assert compatible["double_vandermonde_case_available"] == "True"
    assert compatible["double_vandermonde_solver_available"] == "True"
