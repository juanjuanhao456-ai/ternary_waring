"""Targeted tests for the general-Waring failure-only start retry."""

import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    benchmark_general_waring_case_with_retry,
    generate_general_waring_pilot_benchmark_cases,
    summarize_general_waring_pilot_benchmark,
)
from ternary_waring.double_vandermonde_sparse.initialization import (
    generate_initial_bc,
)


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_cli():
    path = EXAMPLES_DIR / "run_double_vandermonde_benchmark.py"
    spec = importlib.util.spec_from_file_location("staged_retry_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _result(case, *, success: bool, runtime: float, nnz: int | None = None):
    nnz = case.true_nnz if nnz is None else nnz
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=case.true_m,
        selected_n=case.true_n,
        recovered_nnz=nnz,
        success=success,
        moment_residual=1e-12 if success else 1e-4,
        polynomial_residual=2e-12 if success else 2e-4,
        runtime_seconds=runtime,
        successful_grid_count=int(success),
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message="success" if success else "failure",
        failure_reason=None if success else "failure",
        difficulty_class=case.difficulty_class,
        rank_lower_bound=nnz if success else None,
        rank_gap=0 if success else None,
        certified_optimal=success,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
    )


def test_retry_is_disabled_by_default_and_success_never_runs_stage_two(
    monkeypatch,
):
    case = generate_general_waring_pilot_benchmark_cases()[0]
    calls = []

    def fake_benchmark(received_case, **kwargs):
        calls.append((received_case, kwargs))
        return _result(case, success=True, runtime=0.25)

    monkeypatch.setattr(
        benchmark_module, "benchmark_double_vandermonde_case", fake_benchmark
    )
    result = benchmark_general_waring_case_with_retry(
        case, max_m=1, max_n=1, n_starts=8
    )

    assert len(calls) == 1
    assert calls[0][0] is case
    assert calls[0][1]["n_starts"] == 8
    assert result.success is True
    assert result.first_stage_success is True
    assert result.retry_executed is False
    assert result.retry_n_starts is None
    assert result.runtime_seconds == 0.25


def test_failed_stage_one_runs_one_retry_and_uses_retry_as_final_result(
    monkeypatch,
):
    case = generate_general_waring_pilot_benchmark_cases()[8]
    calls = []

    def fake_benchmark(received_case, **kwargs):
        calls.append((received_case, kwargs.copy()))
        return _result(
            case,
            success=kwargs["n_starts"] == 16,
            runtime=0.5 if kwargs["n_starts"] == 8 else 1.25,
        )

    monkeypatch.setattr(
        benchmark_module, "benchmark_double_vandermonde_case", fake_benchmark
    )
    result = benchmark_general_waring_case_with_retry(
        case,
        max_m=case.search_max_m,
        max_n=case.search_max_n,
        n_starts=8,
        retry_n_starts=16,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        catalecticant_guided_pruning=True,
        adaptive_multistart=True,
    )

    assert [kwargs["n_starts"] for _, kwargs in calls] == [8, 16]
    assert all(received_case is case for received_case, _ in calls)
    assert all(
        (kwargs["max_m"], kwargs["max_n"])
        == (case.search_max_m, case.search_max_n)
        for _, kwargs in calls
    )
    assert all(kwargs["optimizer_gtol"] == 1e-12 for _, kwargs in calls)
    assert result.success is True
    assert result.first_stage_success is False
    assert result.retry_executed is True
    assert result.final_success is True
    assert result.initial_n_starts == 8
    assert result.retry_n_starts == 16
    assert result.first_stage_runtime_seconds == 0.5
    assert result.retry_runtime_seconds == 1.25
    assert result.runtime_seconds == 1.75


def test_retry_initialization_is_an_exact_prefix_for_every_case_grid():
    case = generate_general_waring_pilot_benchmark_cases()[17]
    for m in range(1, case.search_max_m + 1):
        for n in range(1, case.search_max_n + 1):
            starts_8 = generate_initial_bc(m, n, 8, case.case_seed, 1.0)
            starts_16 = generate_initial_bc(m, n, 16, case.case_seed, 1.0)
            for (b8, c8), (b16, c16) in zip(
                starts_8, starts_16[:8], strict=True
            ):
                np.testing.assert_array_equal(b8, b16)
                np.testing.assert_array_equal(c8, c16)


def test_summary_counts_stage_one_retry_and_final_success():
    cases = generate_general_waring_pilot_benchmark_cases()[:3]
    results = [
        _result(cases[0], success=True, runtime=0.1),
        _result(cases[1], success=True, runtime=0.3),
        _result(cases[2], success=False, runtime=0.4),
    ]
    results[0].first_stage_success = True
    results[0].final_success = True
    results[1].first_stage_success = False
    results[1].retry_executed = True
    results[1].final_success = True
    results[2].first_stage_success = False
    results[2].retry_executed = True
    results[2].final_success = False

    summary = summarize_general_waring_pilot_benchmark(results)
    assert summary["stage1_success_count"] == 1
    assert summary["retry_case_count"] == 2
    assert summary["retry_success_count"] == 1
    assert summary["final_success_count"] == 2
    assert summary["total_runtime_seconds"] == pytest.approx(0.8)


def test_cli_forwards_retry_and_records_resume_identity(tmp_path, monkeypatch):
    cli = _load_cli()
    case = generate_general_waring_pilot_benchmark_cases()[0]
    result = _result(case, success=True, runtime=0.1)
    captured = {}

    monkeypatch.setattr(
        cli,
        "generate_general_waring_pilot_benchmark_cases",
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
            "general_waring_pilot_v1",
            "--n-starts",
            "8",
            "--retry-n-starts",
            "16",
            "--optimizer-gtol",
            "1e-12",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0

    assert captured["manifest"] == [case]
    assert captured["kwargs"]["n_starts"] == 8
    assert captured["kwargs"]["retry_n_starts"] == 16
    assert captured["kwargs"]["batch_runner"] is cli.run_general_waring_pilot_benchmark
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert config["initial_n_starts"] == 8
    assert config["retry_n_starts"] == 16
    assert summary["initial_n_starts"] == 8
    assert summary["retry_n_starts"] == 16

    changed = dict(config, retry_n_starts=32)
    with pytest.raises(ValueError, match="retry_n_starts"):
        cli._validate_resume_config(changed, tmp_path / "config.json")


def test_retry_is_general_only_and_structured_defaults_are_unchanged():
    cli = _load_cli()
    structured = cli._build_parser().parse_args(
        ["--benchmark", "structured_large_v1"]
    )
    assert structured.retry_n_starts is None

    with pytest.raises(ValueError, match="general_waring_pilot_v1"):
        cli.main(
            [
                "--benchmark",
                "structured_large_v1",
                "--retry-n-starts",
                "16",
            ]
        )
    with pytest.raises(ValueError, match="greater than"):
        cli.main(
            [
                "--benchmark",
                "general_waring_pilot_v1",
                "--n-starts",
                "8",
                "--retry-n-starts",
                "8",
            ]
        )


def test_parallel_retry_path_preserves_case_bounds_and_manifest_order(
    tmp_path, monkeypatch
):
    cli = _load_cli()
    cases = generate_general_waring_pilot_benchmark_cases()[:3]
    received = []

    def fake_worker(
        case,
        max_m,
        max_n,
        n_starts,
        retry_n_starts,
        residual_tol,
        adaptive_multistart=False,
        catalecticant_guided_pruning=False,
        optimizer_gtol=1e-8,
    ):
        received.append(
            (
                case.case_id,
                max_m,
                max_n,
                n_starts,
                retry_n_starts,
                optimizer_gtol,
            )
        )
        return _result(case, success=True, runtime=0.1)

    monkeypatch.setattr(cli, "_run_general_waring_retry_case_worker", fake_worker)
    results = cli._run_resumable_stability_benchmark(
        cases,
        results_path=tmp_path / "results.csv",
        max_m=4,
        max_n=4,
        n_starts=8,
        retry_n_starts=16,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        use_case_search_bounds=True,
        workers=2,
        executor_factory=ThreadPoolExecutor,
    )

    assert [result.case_id for result in results] == [case.case_id for case in cases]
    assert sorted(received) == sorted(
        (
            case.case_id,
            case.search_max_m,
            case.search_max_n,
            8,
            16,
            1e-12,
        )
        for case in cases
    )
