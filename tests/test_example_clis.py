"""Regression tests for the example CLI entry points.

The ``status`` subcommands previously crashed with
``AttributeError: 'Namespace' object has no attribute 'no_resume'``
because the shared configuration printer accessed flags that the
``status`` subparser does not define.  These tests run the real
``main()`` functions with monkeypatched data sources.
"""

import importlib.util
import csv
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ternary_waring.double_vandermonde_sparse.ablation import (
    FIXED_GRID,
    FULL,
    NO_PRUNING,
    SINGLE_START,
    DoubleVandermondeAblationVariantResult,
)
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    generate_double_vandermonde_comparison_cases,
    generate_double_vandermonde_correctness_cases,
    generate_double_vandermonde_general_extension_v1_cases,
    generate_double_vandermonde_general_extension_v1_pilot_cases,
    generate_double_vandermonde_numerical_boundary_v1_cases,
    generate_double_vandermonde_numerical_boundary_v1_pilot_cases,
    generate_double_vandermonde_high_degree_cases,
    generate_double_vandermonde_scale_cases,
    generate_double_vandermonde_scale_stress_v1_cases,
    generate_double_vandermonde_stability_cases,
    generate_double_vandermonde_structured_extension_v1_cases,
    generate_double_vandermonde_structured_extension_v1_pilot_cases,
    generate_double_vandermonde_structured_large_v1_cases,
    generate_double_vandermonde_stress_cases,
)
from ternary_waring.double_vandermonde_sparse.comparison import (
    DoubleVandermondeBaselineComparisonResult,
    SolverComparisonMetrics,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_example(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mock_stability_result(
    case,
    *,
    success=True,
    runtime=0.25,
    diagnostic_rank_lower_bound=None,
):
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
        runtime_seconds=runtime,
        successful_grid_count=1 if success else 0,
        support_recovery_evaluable=success,
        support_recovered=True if success else None,
        node_match_error=0.0 if success else None,
        weight_match_error=0.0 if success else None,
        message="mock stability success" if success else "mock stability failure",
        failure_reason=None if success else "mock stability failure",
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        rank_lower_bound=case.true_nnz if success else None,
        rank_gap=0 if success else None,
        certified_optimal=success,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
        diagnostic_rank_lower_bound=diagnostic_rank_lower_bound,
    )


@pytest.fixture(scope="module")
def general_extension_v1_pilot_cases():
    return generate_double_vandermonde_general_extension_v1_pilot_cases()


@pytest.fixture(scope="module")
def general_extension_v1_cases():
    return generate_double_vandermonde_general_extension_v1_cases()


@pytest.fixture(scope="module")
def numerical_boundary_v1_pilot_cases():
    return generate_double_vandermonde_numerical_boundary_v1_pilot_cases()


@pytest.fixture(scope="module")
def numerical_boundary_v1_cases():
    return generate_double_vandermonde_numerical_boundary_v1_cases()


@pytest.fixture(scope="module")
def scale_stress_v1_cases():
    return generate_double_vandermonde_scale_stress_v1_cases()


def _timeout_test_process_entry(
    result_queue,
    case,
    max_m,
    max_n,
    n_starts,
    retry_n_starts,
    residual_tol,
    adaptive_multistart,
    catalecticant_guided_pruning,
    optimizer_gtol,
):
    del (
        max_m,
        max_n,
        n_starts,
        retry_n_starts,
        residual_tol,
        adaptive_multistart,
        catalecticant_guided_pruning,
        optimizer_gtol,
    )
    if case.replicate == 1:
        time.sleep(30.0)
    result_queue.put(("completed", _mock_stability_result(case)))


def _scale_timeout_test_process_entry(
    result_queue,
    case,
    max_m,
    max_n,
    n_starts,
    residual_tol,
    adaptive_multistart,
    catalecticant_guided_pruning,
    optimizer_gtol,
):
    del (
        max_m,
        max_n,
        n_starts,
        residual_tol,
        adaptive_multistart,
        catalecticant_guided_pruning,
        optimizer_gtol,
    )
    if case.replicate == 1:
        time.sleep(30.0)
    elif case.replicate == 2:
        result_queue.put(("worker_error", "RuntimeError", "synthetic crash"))
        return
    result_queue.put(("completed", _mock_stability_result(case)))


def _mock_comparison_metrics(
    *, success=True, rank=2, residual=1e-12, runtime=0.1, lower_bound=2
):
    gap = rank - lower_bound if success and rank is not None else None
    return SolverComparisonMetrics(
        success=success,
        recovered_rank=rank if success else None,
        polynomial_residual=residual if success else None,
        runtime_seconds=runtime,
        failure_stage=None,
        failure_reason=None if success else "mock solver failure",
        rank_gap=gap,
        certified_optimal=gap == 0 if gap is not None else False,
    )


def _mock_comparison_result(case, *, baseline_success=True):
    return DoubleVandermondeBaselineComparisonResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        planted_nnz=case.true_nnz,
        rank_lower_bound=case.true_nnz,
        lower_bound_evaluable=True,
        double_vandermonde=_mock_comparison_metrics(
            rank=case.true_nnz,
            lower_bound=case.true_nnz,
        ),
        baseline=_mock_comparison_metrics(
            success=baseline_success,
            rank=case.true_nnz,
            runtime=0.2,
            lower_bound=case.true_nnz,
        ),
    )


def test_coordinate_rescue_status_subcommand_runs(tmp_path, monkeypatch, capsys):
    mod = _load_example("run_coordinate_rescue")
    formal_csv = tmp_path / "raw_results.csv"
    formal_csv.write_text("case_id\n", encoding="utf-8")

    monkeypatch.setattr(mod, "_formal_csv_path", lambda: str(formal_csv))
    monkeypatch.setattr(mod, "get_c_failures", lambda: [])
    monkeypatch.setattr(mod, "compute_rescue_status", lambda *args, **kwargs: {
        "total_cases": 0,
        "completed": 0,
        "completed_rescued": 0,
        "completed_unrescued": 0,
        "completed_c_stage_escaped": 0,
        "remaining": 0,
        "pct_complete": 0.0,
    })
    monkeypatch.setattr(sys, "argv", ["run_coordinate_rescue.py", "status"])

    mod.main()

    out = capsys.readouterr().out
    assert "Total C-failure cases: 0" in out
    assert "Progress:             0.0%" in out


def test_downstream_e_rescue_status_subcommand_runs(tmp_path, monkeypatch, capsys):
    mod = _load_example("run_downstream_e_rescue")

    monkeypatch.setattr(
        mod, "select_downstream_cases", lambda source_dir, e_stage_only=True: [])
    monkeypatch.setattr(
        mod, "compute_downstream_e_status", lambda *args, **kwargs: {
            "total_cases": 0,
            "completed": 0,
            "completed_rescued": 0,
            "remaining": 0,
            "pct_complete": 0.0,
        })
    monkeypatch.setattr(sys, "argv", [
        "run_downstream_e_rescue.py", "status", "--source-dir", str(tmp_path)])

    mod.main()

    out = capsys.readouterr().out
    assert "Total selected:        0" in out
    assert "Progress:              0.0%" in out


def test_double_vandermonde_benchmark_cli_smoke_writes_outputs(
    tmp_path, monkeypatch, capsys
):
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_correctness_cases()[:2]
    captured = {}

    results = [
        DoubleVandermondeBenchmarkResult(
            case_id=case.case_id,
            structure_class=case.structure_class,
            degree=case.degree,
            true_m=case.true_m,
            true_n=case.true_n,
            true_nnz=case.true_nnz,
            selected_m=case.true_m if index == 0 else None,
            selected_n=case.true_n if index == 0 else None,
            recovered_nnz=case.true_nnz if index == 0 else None,
            success=index == 0,
            moment_residual=1e-12 if index == 0 else None,
            polynomial_residual=2e-13 if index == 0 else None,
            runtime_seconds=0.25 + index,
            successful_grid_count=1 if index == 0 else 0,
            support_recovery_evaluable=index == 0,
            support_recovered=True if index == 0 else None,
            node_match_error=0.0 if index == 0 else None,
            weight_match_error=0.0 if index == 0 else None,
            message="success" if index == 0 else "simulated failure",
            failure_reason=None if index == 0 else "simulated failure",
            rank_lower_bound=case.true_nnz if index == 0 else None,
            rank_gap=0 if index == 0 else None,
            certified_optimal=index == 0,
        )
        for index, case in enumerate(cases)
    ]

    def fake_generate(global_seed):
        captured["global_seed"] = global_seed
        return cases

    def fake_run(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["run_kwargs"] = dict(kwargs)
        callback = kwargs["progress_callback"]
        for index, (case, result) in enumerate(zip(cases, results), start=1):
            callback(index, len(cases), case, result)
        return results

    monkeypatch.setattr(
        mod, "generate_double_vandermonde_correctness_cases", fake_generate
    )
    monkeypatch.setattr(
        mod, "run_double_vandermonde_correctness_benchmark", fake_run
    )

    exit_code = mod.main(
        [
            "--global-seed", "3030",
            "--max-m", "2",
            "--max-n", "3",
            "--n-starts", "4",
            "--adaptive-multistart",
            "--residual-tol", "1e-7",
            "--output-dir", str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert captured["global_seed"] == 3030
    assert captured["manifest"] == cases
    run_kwargs = captured["run_kwargs"]
    assert run_kwargs["max_m"] == 2
    assert run_kwargs["max_n"] == 3
    assert run_kwargs["n_starts"] == 4
    assert run_kwargs["adaptive_multistart"] is True
    assert run_kwargs["residual_tol"] == 1e-7

    with (tmp_path / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    assert config["adaptive_multistart"] is True

    with (tmp_path / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["case_id"] == cases[0].case_id
    assert rows[0]["success"] == "True"
    assert rows[0]["rank_lower_bound"] == str(cases[0].true_nnz)
    assert rows[0]["rank_gap"] == "0"
    assert rows[0]["certified_optimal"] == "True"
    assert rows[1]["case_id"] == cases[1].case_id
    assert rows[1]["success"] == "False"
    assert rows[1]["failure_reason"] == "simulated failure"
    assert rows[1]["rank_lower_bound"] == ""
    assert rows[1]["rank_gap"] == ""
    assert rows[1]["certified_optimal"] == "False"

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert summary["total"] == 2
    assert summary["success_count"] == 1
    assert summary["success_rate"] == 0.5
    assert config["global_seed"] == 3030
    assert config["case_count"] == 2
    assert config["solver_seed_policy"] == "case_seed"

    out = capsys.readouterr().out
    assert "[ 1/2]" in out
    assert "[ 2/2]" in out
    assert "Completed: 1/2 successful (50.0%)" in out


def test_double_vandermonde_stress_cli_uses_stress_defaults(
    tmp_path, monkeypatch
):
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_stress_cases()[:1]
    captured = {}

    def fake_generate(global_seed):
        captured["global_seed"] = global_seed
        return cases

    def fake_run(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["run_kwargs"] = dict(kwargs)
        return []

    monkeypatch.setattr(
        mod, "generate_double_vandermonde_stress_cases", fake_generate
    )
    monkeypatch.setattr(
        mod, "run_double_vandermonde_correctness_benchmark", fake_run
    )

    exit_code = mod.main(
        ["--benchmark", "stress", "--output-dir", str(tmp_path)]
    )

    assert exit_code == 0
    assert captured["global_seed"] == 2028
    assert captured["manifest"] == cases
    assert captured["run_kwargs"]["max_m"] == 4
    assert captured["run_kwargs"]["max_n"] == 4
    assert captured["run_kwargs"]["n_starts"] == 8
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert config["benchmark"] == "stress"
    assert config["case_count"] == 1
    assert summary["total"] == 0
    assert "selected_grid_match_count" not in summary


def test_double_vandermonde_stability_cli_smoke_uses_defaults_and_metadata(
    tmp_path, monkeypatch
):
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_stability_cases()[4]
    result = DoubleVandermondeBenchmarkResult(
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
        polynomial_residual=2e-13,
        runtime_seconds=0.25,
        successful_grid_count=1,
        support_recovery_evaluable=True,
        support_recovered=True,
        node_match_error=0.0,
        weight_match_error=0.0,
        message="mock stability success",
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
    )
    captured = {}

    def fake_generate(global_seed):
        captured["global_seed"] = global_seed
        return [case]

    def fake_run(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        return [result]

    monkeypatch.setattr(
        mod, "generate_double_vandermonde_stability_cases", fake_generate
    )
    monkeypatch.setattr(
        mod, "run_double_vandermonde_stability_benchmark", fake_run
    )
    monkeypatch.chdir(tmp_path)

    assert mod.main(["--benchmark", "stability"]) == 0

    output_dir = (
        tmp_path / "results" / "double_vandermonde_stability_seed2030"
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert captured["global_seed"] == 2030
    assert captured["manifest"] == [case]
    assert captured["kwargs"]["max_m"] == 3
    assert captured["kwargs"]["max_n"] == 3
    assert captured["kwargs"]["n_starts"] == 8
    assert captured["kwargs"]["residual_tol"] == 1e-8
    assert config["benchmark"] == "stability"
    assert config["case_count"] == 1
    assert summary["overall"]["success_count"] == 1
    assert rows[0]["difficulty_class"] == case.difficulty_class
    assert rows[0]["replicate"] == str(case.replicate)


def test_high_degree_cli_smoke_uses_defaults_and_same_command_resumes(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_high_degree_cases()[0]
    result = _mock_stability_result(case)
    calls = []

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_high_degree_cases",
        lambda global_seed: [case],
    )

    def fake_high_degree_runner(manifest, **kwargs):
        calls.append((list(manifest), kwargs))
        return [result]

    monkeypatch.setattr(
        mod,
        "run_double_vandermonde_high_degree_benchmark",
        fake_high_degree_runner,
    )
    monkeypatch.chdir(tmp_path)
    command = ["--benchmark", "high_degree"]

    assert mod.main(command) == 0
    assert mod.main(command) == 0

    output_dir = (
        tmp_path
        / "results"
        / "double_vandermonde_high_degree_seed2031"
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(calls) == 1
    assert calls[0][0] == [case]
    assert calls[0][1]["max_m"] == 3
    assert calls[0][1]["max_n"] == 3
    assert calls[0][1]["n_starts"] == 8
    assert calls[0][1]["residual_tol"] == 1e-8
    assert config["benchmark"] == "high_degree"
    assert config["global_seed"] == 2031
    assert config["case_count"] == 1
    assert config["workers"] == 1
    assert summary["overall"]["certified_optimal_count"] == 1
    assert summary["overall"]["certified_optimal_rate"] == 1.0
    assert set(summary["by_degree"]) == {str(case.degree)}
    assert rows[0]["difficulty_class"] == case.difficulty_class
    assert rows[0]["replicate"] == str(case.replicate)
    assert rows[0]["rank_lower_bound"] == str(case.true_nnz)
    assert rows[0]["rank_gap"] == "0"
    assert rows[0]["certified_optimal"] == "True"


def test_scale_cli_smoke_uses_five_by_five_bound_and_resumes(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_scale_cases()[0]
    result = _mock_stability_result(case)
    calls = []

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_scale_cases",
        lambda global_seed: [case],
    )

    def fake_scale_runner(manifest, **kwargs):
        calls.append((list(manifest), kwargs))
        return [result]

    monkeypatch.setattr(
        mod,
        "run_double_vandermonde_scale_benchmark",
        fake_scale_runner,
    )
    monkeypatch.chdir(tmp_path)
    command = ["--benchmark", "scale"]

    assert mod.main(command) == 0
    assert mod.main(command) == 0

    output_dir = (
        tmp_path / "results" / "double_vandermonde_scale_seed2032"
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(calls) == 1
    assert calls[0][0] == [case]
    assert calls[0][1]["max_m"] == 5
    assert calls[0][1]["max_n"] == 5
    assert calls[0][1]["n_starts"] == 8
    assert calls[0][1]["residual_tol"] == 1e-8
    assert config["benchmark"] == "scale"
    assert config["global_seed"] == 2032
    assert config["case_count"] == 1
    assert config["workers"] == 1
    assert summary["overall"]["certified_optimal_rate"] == 1.0
    assert set(summary["by_degree"]) == {str(case.degree)}
    assert set(summary["by_scale_class"]) == {case.scale_class}
    assert set(summary["by_true_grid"]) == {
        f"{case.true_m}x{case.true_n}"
    }
    assert rows[0]["scale_class"] == case.scale_class
    assert rows[0]["true_m"] == str(case.true_m)
    assert rows[0]["true_n"] == str(case.true_n)
    assert rows[0]["true_nnz"] == str(case.true_nnz)
    assert rows[0]["rank_lower_bound"] == str(case.true_nnz)
    assert rows[0]["rank_gap"] == "0"
    assert rows[0]["certified_optimal"] == "True"


def test_structured_large_v1_cli_uses_manifest_metadata_and_opt_ins(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_structured_large_v1_cases()[:2]
    result = _mock_stability_result(cases[0])
    captured = {}

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_structured_large_v1_cases",
        lambda global_seed: cases,
    )
    monkeypatch.setattr(
        mod,
        "validate_double_vandermonde_structured_large_v1_manifest",
        lambda manifest: None,
    )

    def fake_resumable(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        mod._atomic_write_results_csv([result], kwargs["results_path"])
        return [result]

    monkeypatch.setattr(
        mod, "_run_resumable_stability_benchmark", fake_resumable
    )
    monkeypatch.chdir(tmp_path)

    assert mod.main(
        [
            "--benchmark", "structured_large_v1",
            "--limit", "1",
            "--workers", "3",
            "--catalecticant-guided-pruning",
            "--adaptive-multistart",
            "--optimizer-gtol", "1e-10",
        ]
    ) == 0

    output_dir = (
        tmp_path
        / "results"
        / "double_vandermonde_structured_large_v1_seed2040"
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert captured["manifest"] == [cases[0]]
    assert captured["kwargs"]["max_m"] == 5
    assert captured["kwargs"]["max_n"] == 5
    assert captured["kwargs"]["workers"] == 3
    assert captured["kwargs"]["use_case_search_bounds"] is True
    assert captured["kwargs"]["catalecticant_guided_pruning"] is True
    assert captured["kwargs"]["adaptive_multistart"] is True
    assert captured["kwargs"]["optimizer_gtol"] == 1e-10
    assert config["benchmark"] == "structured_large_v1"
    assert config["global_seed"] == 2040
    assert config["case_count"] == 1
    assert config["limit"] == 1
    assert config["search_bound_policy"] == "case_metadata"
    assert config["optimizer_gtol"] == 1e-10
    assert rows[0]["benchmark_layer"] == "A"
    assert rows[0]["profile_id"] == cases[0].profile_id
    assert rows[0]["cost_class"] == "cheap"
    assert rows[0]["search_max_m"] == "3"
    assert rows[0]["search_max_n"] == "3"


def test_structured_extension_v1_pilot60_cli_uses_existing_grouped_runner(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_structured_extension_v1_pilot_cases()[:2]
    result = _mock_stability_result(cases[0])
    case_id_file = tmp_path / "s2-pilot.txt"
    case_id_file.write_text(
        f"{cases[1].case_id}\n{cases[0].case_id}\n",
        encoding="utf-8",
    )
    captured = {}

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_structured_extension_v1_pilot_cases",
        lambda global_seed: cases,
    )

    def fake_resumable(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        mod._atomic_write_results_csv([result], kwargs["results_path"])
        return [result]

    monkeypatch.setattr(
        mod, "_run_resumable_stability_benchmark", fake_resumable
    )
    monkeypatch.chdir(tmp_path)

    assert mod.main(
        [
            "--benchmark", "structured-extension-v1-pilot60",
            "--case-id-file", str(case_id_file),
            "--workers", "16",
        ]
    ) == 0

    output_dir = (
        tmp_path
        / "results"
        / "double_vandermonde_structured-extension-v1-pilot60_seed2050"
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))

    assert captured["manifest"] == cases
    assert captured["kwargs"]["max_m"] == 6
    assert captured["kwargs"]["max_n"] == 6
    assert captured["kwargs"]["workers"] == 16
    assert captured["kwargs"]["use_case_search_bounds"] is True
    assert config["benchmark"] == "structured-extension-v1-pilot60"
    assert config["global_seed"] == 2050
    assert config["case_count"] == 2
    assert config["case_filter_type"] == "case_id_file"
    assert config["case_id_hash"] == mod._case_id_hash(cases)
    assert config["search_bound_policy"] == "case_metadata"


def test_structured_extension_v1_cli_uses_locked_staged_grouped_runner(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_structured_extension_v1_cases()[:2]
    result = _mock_stability_result(cases[0])
    case_id_file = tmp_path / "s2-formal.txt"
    case_id_file.write_text(
        f"{cases[1].case_id}\n{cases[0].case_id}\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_generator(global_seed):
        captured["global_seed"] = global_seed
        return cases

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_structured_extension_v1_cases",
        fake_generator,
    )

    def fake_resumable(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        captured["kwargs"] = kwargs
        mod._atomic_write_results_csv([result], kwargs["results_path"])
        return [result]

    monkeypatch.setattr(
        mod, "_run_resumable_stability_benchmark", fake_resumable
    )
    monkeypatch.chdir(tmp_path)

    assert mod.main(
        [
            "--benchmark", "structured-extension-v1",
            "--case-id-file", str(case_id_file),
            "--workers", "16",
            "--case-timeout-seconds", "3600",
        ]
    ) == 0

    output_dir = (
        tmp_path
        / "results"
        / "double_vandermonde_structured-extension-v1_seed2050"
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))

    assert captured["global_seed"] == 2050
    assert captured["manifest"] == cases
    assert captured["kwargs"]["max_m"] == 6
    assert captured["kwargs"]["max_n"] == 6
    assert captured["kwargs"]["n_starts"] == 8
    assert captured["kwargs"]["retry_n_starts"] == 16
    assert captured["kwargs"]["residual_tol"] == 1e-8
    assert captured["kwargs"]["optimizer_gtol"] == 1e-8
    assert captured["kwargs"]["catalecticant_guided_pruning"] is True
    assert captured["kwargs"]["adaptive_multistart"] is True
    assert captured["kwargs"]["workers"] == 16
    assert captured["kwargs"]["case_timeout_seconds"] == 3600.0
    assert captured["kwargs"]["use_case_search_bounds"] is True
    assert (
        captured["kwargs"]["batch_runner"]
        is mod.run_general_waring_pilot_benchmark
    )
    assert config["benchmark"] == "structured-extension-v1"
    assert config["case_count"] == 2
    assert config["case_filter_type"] == "case_id_file"
    assert config["case_id_hash"] == mod._case_id_hash(cases)
    assert config["initial_n_starts"] == 8
    assert config["retry_n_starts"] == 16
    assert config["case_timeout_seconds"] == 3600.0
    assert config["search_bound_policy"] == "case_metadata"


def test_case_timeout_argument_validation_and_scope(tmp_path) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    for invalid in ("0", "-1", "inf", "nan"):
        with pytest.raises(SystemExit):
            mod._build_parser().parse_args(
                ["--case-timeout-seconds", invalid]
            )

    with pytest.raises(
        ValueError,
        match="case-timeout-seconds.*structured-extension-v1",
    ):
        mod.main(
            [
                "--benchmark", "stability",
                "--case-timeout-seconds", "1",
                "--output-dir", str(tmp_path / "output"),
            ]
        )


def test_staged_case_timeout_is_killed_checkpointed_and_resumable(
    tmp_path,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_stability_cases()[:2]
    assert [case.replicate for case in cases] == [0, 1]
    results_path = tmp_path / "timeout-results.csv"
    active_before = {process.pid for process in mp.active_children()}

    results = mod._run_resumable_stability_benchmark(
        cases,
        results_path=results_path,
        max_m=3,
        max_n=3,
        n_starts=8,
        retry_n_starts=16,
        residual_tol=1e-8,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        workers=2,
        case_timeout_seconds=5.0,
        timeout_process_target=_timeout_test_process_entry,
    )

    fast, timed_out = results
    assert fast.success is True
    assert timed_out.success is False
    assert timed_out.final_success is False
    assert timed_out.failure_reason == "case_timeout"
    assert timed_out.message == (
        "case exceeded wall-clock timeout of 5 seconds"
    )
    assert timed_out.runtime_seconds >= 5.0
    assert timed_out.first_stage_success is None
    assert timed_out.retry_executed is None
    assert timed_out.first_stage_runtime_seconds is None
    assert timed_out.retry_runtime_seconds is None
    assert timed_out.benchmark_layer == cases[1].benchmark_layer
    assert timed_out.difficulty_class == cases[1].difficulty_class
    assert timed_out.degree == cases[1].degree
    assert timed_out.true_m == cases[1].true_m
    assert timed_out.true_n == cases[1].true_n
    assert timed_out.true_nnz == cases[1].true_nnz
    assert timed_out.cost_class == cases[1].cost_class
    assert {
        process.pid for process in mp.active_children()
    } <= active_before

    with results_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == [
        case.case_id for case in cases
    ]
    assert rows[1]["failure_reason"] == "case_timeout"
    assert rows[1]["retry_executed"] == ""

    resumed = mod._run_resumable_stability_benchmark(
        cases,
        results_path=results_path,
        max_m=3,
        max_n=3,
        n_starts=8,
        retry_n_starts=16,
        residual_tol=1e-8,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        workers=2,
        case_timeout_seconds=5.0,
        timeout_process_target=_timeout_test_process_entry,
    )
    assert [result.case_id for result in resumed] == [
        case.case_id for case in cases
    ]
    assert resumed[0].success is True
    assert resumed[1].failure_reason == "case_timeout"
    assert resumed[1].retry_executed is None


def test_staged_case_timeout_does_not_fire_on_early_join_return(
    monkeypatch,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_stability_cases()[0]
    expected = _mock_stability_result(case)
    now = [0.0]
    join_timeouts = []
    terminate_calls = []
    closed = []

    class FakeQueue:
        def get(self, timeout):
            assert timeout == 1.0
            return ("completed", expected)

        def close(self):
            pass

        def join_thread(self):
            pass

    class FakeProcess:
        def __init__(self, *, target, args):
            self.alive = False
            self.exitcode = 0

        def start(self):
            self.alive = True

        def join(self, timeout=None):
            join_timeouts.append(timeout)
            if len(join_timeouts) == 1:
                now[0] = 17.418231576681137
                return
            self.alive = False

        def is_alive(self):
            return self.alive

        def terminate(self):
            terminate_calls.append("terminate")

        def kill(self):
            terminate_calls.append("kill")

        def close(self):
            closed.append(True)

    class FakeContext:
        def Queue(self, maxsize):
            assert maxsize == 1
            return FakeQueue()

        def Process(self, *, target, args):
            assert target is mod._timed_staged_case_process_entry
            assert args[1] == case
            return FakeProcess(target=target, args=args)

    monkeypatch.setattr(mod.mp, "get_context", lambda method: FakeContext())
    monkeypatch.setattr(mod.time, "perf_counter", lambda: now[0])

    result = mod._run_staged_case_with_timeout(
        case,
        max_m=3,
        max_n=3,
        n_starts=8,
        retry_n_starts=16,
        residual_tol=1e-8,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        optimizer_gtol=1e-12,
        timeout_seconds=3600.0,
    )

    assert result is expected
    assert terminate_calls == []
    assert closed == [True]
    assert join_timeouts[0] == 3600.0
    assert join_timeouts[1] == pytest.approx(
        3600.0 - 17.418231576681137
    )


def test_structured_extension_v1_pilot60_case_id_file_rejects_unknown(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_structured_extension_v1_pilot_cases()[:2]
    case_id_file = tmp_path / "unknown-s2-case.txt"
    case_id_file.write_text("not-in-the-pilot\n", encoding="utf-8")

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_structured_extension_v1_pilot_cases",
        lambda global_seed: cases,
    )

    with pytest.raises(
        ValueError,
        match="Unknown case_id.*structured-extension-v1-pilot60",
    ):
        mod.main(
            [
                "--benchmark", "structured-extension-v1-pilot60",
                "--case-id-file", str(case_id_file),
                "--output-dir", str(tmp_path / "output"),
            ]
        )


def test_general_extension_v1_pilot40_name_and_manifest_count(
    general_extension_v1_pilot_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    args = mod._build_parser().parse_args(
        ["--benchmark", "general-extension-v1-pilot40"]
    )
    assert args.benchmark == "general-extension-v1-pilot40"
    assert len(general_extension_v1_pilot_cases) == 40


def test_general_extension_v1_pilot40_cli_uses_staged_profile_bounds_and_resume(
    tmp_path,
    monkeypatch,
    general_extension_v1_pilot_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    selected = [
        next(
            case
            for case in general_extension_v1_pilot_cases
            if case.profile_id == profile_id
        )
        for profile_id in ("G2a", "G2b", "G2c", "G2d", "G2e", "G2f")
    ]
    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_general_extension_v1_pilot_cases",
        lambda global_seed: selected,
    )
    calls = []

    def fake_staged_runner(manifest, **kwargs):
        case = list(manifest)[0]
        calls.append((case, kwargs))
        return [_mock_stability_result(case)]

    monkeypatch.setattr(
        mod, "run_general_waring_pilot_benchmark", fake_staged_runner
    )
    record_only_calls = []
    original_record_only = mod._general_extension_v1_record_only_result

    def tracked_record_only(case):
        record_only_calls.append(case.case_id)
        return original_record_only(case)

    monkeypatch.setattr(
        mod, "_general_extension_v1_record_only_result", tracked_record_only
    )
    output_dir = tmp_path / "g2-pilot40"
    command = [
        "--benchmark", "general-extension-v1-pilot40",
        "--output-dir", str(output_dir),
    ]

    assert mod.main(command) == 0
    assert [case.profile_id for case, _ in calls] == [
        "G2a",
        "G2b",
        "G2c",
        "G2d",
        "G2f",
    ]
    g2c = next(case for case in selected if case.profile_id == "G2c")
    g2d = next(case for case in selected if case.profile_id == "G2d")
    expected_bounds = {
        "G2a": (4, 4),
        "G2b": (4, 4),
        "G2c": (g2c.planted_term_count,) * 2,
        "G2d": (g2d.planted_term_count,) * 2,
        "G2f": (5, 5),
    }
    assert {
        case.profile_id: (kwargs["max_m"], kwargs["max_n"])
        for case, kwargs in calls
    } == expected_bounds
    assert all(
        kwargs["n_starts"] == 8
        and kwargs["retry_n_starts"] == 16
        and kwargs["residual_tol"] == 1e-8
        and kwargs["optimizer_gtol"] == 1e-12
        and kwargs["catalecticant_guided_pruning"] is True
        and kwargs["adaptive_multistart"] is True
        for _, kwargs in calls
    )

    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert config["benchmark"] == "general-extension-v1-pilot40"
    assert config["initial_n_starts"] == 8
    assert config["retry_n_starts"] == 16
    assert config["optimizer_gtol"] == 1e-12
    assert config["residual_tol"] == 1e-8
    assert config["catalecticant_guided_pruning"] is True
    assert config["adaptive_multistart"] is True
    assert config["search_bound_policy"] == "case_metadata"
    assert "case_timeout_seconds" not in config
    assert summary["total_cases"] == 6
    assert summary["solver_evaluable_count"] == 5
    assert summary["solver_success_count"] == 5
    assert summary["solver_failure_count"] == 0
    assert summary["record_only_count"] == 1
    assert summary["solver_success_rate"] == 1.0

    g2e_row = next(row for row in rows if row["profile_id"] == "G2e")
    assert g2e_row["success"] == "False"
    assert g2e_row["solver_evaluable"] == "False"
    assert g2e_row["search_policy"] == "record_only"
    assert (
        g2e_row["evaluation_denominator_class"]
        == "out_of_model_record_only"
    )
    assert g2e_row["initial_n_starts"] == ""
    assert g2e_row["retry_n_starts"] == ""
    assert g2e_row["planted_a_values"]
    assert g2e_row["planted_b_values"]
    assert g2e_row["planted_c_values"]
    assert g2e_row["planted_lambda_values"]
    assert len(record_only_calls) == 1

    assert mod.main(command) == 0
    assert len(calls) == 5
    assert len(record_only_calls) == 1


def test_general_extension_v1_pilot40_case_id_subset_validation(
    tmp_path,
    general_extension_v1_pilot_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    manifest = mod._adapt_general_extension_v1_pilot_cases(
        general_extension_v1_pilot_cases
    )
    requested_cases = (manifest[0], manifest[12], manifest[-1])
    case_id_file = tmp_path / "g2-subset.txt"
    case_id_file.write_text(
        "\n".join(case.case_id for case in reversed(requested_cases)) + "\n",
        encoding="utf-8",
    )
    requested_ids = mod._read_case_ids(case_id_file)
    selected = mod._select_cases_by_id(
        manifest,
        requested_ids,
        benchmark_name="general-extension-v1-pilot40",
    )
    assert selected == list(requested_cases)

    duplicate_file = tmp_path / "g2-duplicate.txt"
    duplicate_file.write_text(
        f"{manifest[0].case_id}\n{manifest[0].case_id}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        mod._read_case_ids(duplicate_file)
    with pytest.raises(
        ValueError,
        match="Unknown case_id.*general-extension-v1-pilot40",
    ):
        mod._select_cases_by_id(
            manifest,
            ["not-a-g2-pilot-case"],
            benchmark_name="general-extension-v1-pilot40",
        )


def test_general_extension_v1_name_manifest_count_and_profiles(
    general_extension_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    args = mod._build_parser().parse_args(
        ["--benchmark", "general-extension-v1"]
    )
    assert args.benchmark == "general-extension-v1"
    assert len(general_extension_v1_cases) == 700
    assert {
        profile_id: sum(
            case.profile_id == profile_id
            for case in general_extension_v1_cases
        )
        for profile_id in ("G2a", "G2b", "G2c", "G2d", "G2e", "G2f")
    } == {
        "G2a": 200,
        "G2b": 50,
        "G2c": 150,
        "G2d": 150,
        "G2e": 100,
        "G2f": 50,
    }


def test_general_extension_v1_reuses_pilot_execution_policy_and_resume(
    tmp_path,
    monkeypatch,
    general_extension_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    selected = [
        next(
            case
            for case in general_extension_v1_cases
            if case.profile_id == profile_id
        )
        for profile_id in ("G2a", "G2b", "G2c", "G2d", "G2e", "G2f")
    ]
    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_general_extension_v1_cases",
        lambda global_seed: selected,
    )
    solver_calls = []

    def fake_staged_runner(manifest, **kwargs):
        case = list(manifest)[0]
        solver_calls.append((case, kwargs))
        return [_mock_stability_result(case)]

    monkeypatch.setattr(
        mod, "run_general_waring_pilot_benchmark", fake_staged_runner
    )
    record_only_calls = []
    original_record_only = mod._general_extension_v1_record_only_result

    def tracked_record_only(case):
        record_only_calls.append(case.case_id)
        return original_record_only(case)

    monkeypatch.setattr(
        mod, "_general_extension_v1_record_only_result", tracked_record_only
    )
    case_id_file = tmp_path / "g2-formal-subset.txt"
    case_id_file.write_text(
        "\n".join(case.case_id for case in reversed(selected)) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "g2-formal"
    command = [
        "--benchmark", "general-extension-v1",
        "--case-id-file", str(case_id_file),
        "--output-dir", str(output_dir),
    ]

    assert mod.main(command) == 0
    assert [case.profile_id for case, _ in solver_calls] == [
        "G2a",
        "G2b",
        "G2c",
        "G2d",
        "G2f",
    ]
    expected_bounds = {
        case.profile_id: (case.search_max_m, case.search_max_n)
        for case in selected
        if case.solver_evaluable
    }
    assert {
        case.profile_id: (kwargs["max_m"], kwargs["max_n"])
        for case, kwargs in solver_calls
    } == expected_bounds
    assert all(
        kwargs["n_starts"] == 8
        and kwargs["retry_n_starts"] == 16
        and kwargs["residual_tol"] == 1e-8
        and kwargs["optimizer_gtol"] == 1e-12
        and kwargs["catalecticant_guided_pruning"] is True
        and kwargs["adaptive_multistart"] is True
        for _, kwargs in solver_calls
    )
    assert len(record_only_calls) == 1
    assert next(
        case for case in selected if case.profile_id == "G2e"
    ).case_id == record_only_calls[0]

    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    with (output_dir / "results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert config["benchmark"] == "general-extension-v1"
    assert config["initial_n_starts"] == 8
    assert config["retry_n_starts"] == 16
    assert config["optimizer_gtol"] == 1e-12
    assert config["residual_tol"] == 1e-8
    assert config["catalecticant_guided_pruning"] is True
    assert config["adaptive_multistart"] is True
    assert config["search_bound_policy"] == "case_metadata"
    assert [row["case_id"] for row in rows] == [
        case.case_id for case in selected
    ]
    assert summary["solver_evaluable_count"] == 5
    assert summary["solver_success_count"] == 5
    assert summary["record_only_count"] == 1
    g2e_row = next(row for row in rows if row["profile_id"] == "G2e")
    assert g2e_row["solver_evaluable"] == "False"
    assert g2e_row["search_policy"] == "record_only"
    assert (
        g2e_row["evaluation_denominator_class"]
        == "out_of_model_record_only"
    )

    assert mod.main(command) == 0
    assert len(solver_calls) == 5
    assert len(record_only_calls) == 1


def test_numerical_boundary_v1_pilot20_name_count_and_profiles(
    numerical_boundary_v1_pilot_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    args = mod._build_parser().parse_args(
        ["--benchmark", "numerical-boundary-v1-pilot20"]
    )
    assert args.benchmark == "numerical-boundary-v1-pilot20"
    assert len(numerical_boundary_v1_pilot_cases) == 20
    assert {
        profile_id: sum(
            case.profile_id == profile_id
            for case in numerical_boundary_v1_pilot_cases
        )
        for profile_id in ("G3a", "G3b", "G3c", "G3d", "G3e", "G3f")
    } == {
        "G3a": 4,
        "G3b": 4,
        "G3c": 3,
        "G3d": 3,
        "G3e": 3,
        "G3f": 3,
    }


def test_numerical_boundary_v1_pilot20_cli_staged_policy_and_denominator(
    tmp_path,
    monkeypatch,
    numerical_boundary_v1_pilot_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    selected = list(numerical_boundary_v1_pilot_cases)
    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_numerical_boundary_v1_pilot_cases",
        lambda global_seed: selected,
    )
    solver_calls = []

    def fake_staged_runner(manifest, **kwargs):
        case = list(manifest)[0]
        solver_calls.append((case, kwargs))
        return [
            _mock_stability_result(
                case,
                diagnostic_rank_lower_bound=(
                    99 if case.profile_id == "G3f" else case.true_nnz
                ),
            )
        ]

    monkeypatch.setattr(
        mod, "run_general_waring_pilot_benchmark", fake_staged_runner
    )
    output_dir = tmp_path / "g3-pilot20"
    command = [
        "--benchmark",
        "numerical-boundary-v1-pilot20",
        "--output-dir",
        str(output_dir),
    ]

    assert mod.main(command) == 0
    assert [case.case_id for case, _ in solver_calls] == [
        case.case_id for case in selected
    ]
    expected_bounds = {
        case.case_id: (case.search_max_m, case.search_max_n)
        for case in selected
    }
    assert {
        case.case_id: (kwargs["max_m"], kwargs["max_n"])
        for case, kwargs in solver_calls
    } == expected_bounds
    assert {
        case.profile_id: (kwargs["max_m"], kwargs["max_n"])
        for case, kwargs in solver_calls
    } == {
        "G3a": (3, 3),
        "G3b": (4, 4),
        "G3c": (4, 4),
        "G3d": (3, 3),
        "G3e": (5, 5),
        "G3f": (3, 3),
    }
    assert all(
        kwargs["n_starts"] == 8
        and kwargs["retry_n_starts"] == 16
        and kwargs["residual_tol"] == 1e-8
        and kwargs["optimizer_gtol"] == 1e-12
        and kwargs["catalecticant_guided_pruning"] is True
        and kwargs["adaptive_multistart"] is True
        for _, kwargs in solver_calls
    )

    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    with (output_dir / "results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert config["benchmark"] == "numerical-boundary-v1-pilot20"
    assert config["case_count"] == 20
    assert config["max_m"] == 5
    assert config["max_n"] == 5
    assert config["initial_n_starts"] == 8
    assert config["retry_n_starts"] == 16
    assert config["optimizer_gtol"] == 1e-12
    assert config["residual_tol"] == 1e-8
    assert config["catalecticant_guided_pruning"] is True
    assert config["adaptive_multistart"] is True
    assert config["search_bound_policy"] == "case_metadata"
    assert "case_timeout_seconds" not in config
    assert summary["total_cases"] == 20
    assert summary["solver_evaluable_count"] == 20
    assert summary["solver_success_count"] == 20
    assert summary["in_model_count"] == 17
    assert summary["in_model_success_count"] == 17
    assert summary["success_count"] == 17
    assert summary["total"] == 17
    assert summary["success_rate"] == 1.0
    assert summary["noisy_non_exact_boundary_count"] == 3
    assert (
        summary["noisy_non_exact_boundary_success_count"] == 3
    )
    assert len(rows) == 20
    g3f_rows = [row for row in rows if row["profile_id"] == "G3f"]
    assert len(g3f_rows) == 3
    assert all(
        row["evaluation_denominator_class"]
        == "noisy_non_exact_boundary"
        for row in g3f_rows
    )
    assert all(
        row["support_recovery_evaluable"] == "False"
        for row in g3f_rows
    )
    g3f_source = next(
        case for case in selected if case.profile_id == "G3f"
    )
    g3f_row = g3f_rows[0]
    assert g3f_row["noise_multiplier"] == str(g3f_source.noise_multiplier)
    assert g3f_row["target_noise_norm"] == str(g3f_source.target_noise_norm)
    assert g3f_row["coefficient_noise_norm"] == str(
        g3f_source.coefficient_noise_norm
    )
    assert g3f_row["clean_reference_available"] == "True"
    assert g3f_row["exact_planted_decomposition"] == "False"
    assert g3f_row["diagnostic_rank_lower_bound"] == "99"

    resumed_results = mod._read_results_csv(output_dir / "results.csv")
    resumed_g3f = next(
        result for result in resumed_results if result.profile_id == "G3f"
    )
    assert resumed_g3f.noise_multiplier == g3f_source.noise_multiplier
    assert resumed_g3f.target_noise_norm == g3f_source.target_noise_norm
    assert (
        resumed_g3f.coefficient_noise_norm
        == g3f_source.coefficient_noise_norm
    )
    assert resumed_g3f.clean_reference_available is True
    assert resumed_g3f.exact_planted_decomposition is False
    assert resumed_g3f.support_recovery_evaluable is False
    assert resumed_g3f.diagnostic_rank_lower_bound == 99

    assert mod.main(command) == 0
    assert len(solver_calls) == 20


def test_numerical_boundary_v1_case_id_subset_validation(
    tmp_path,
    numerical_boundary_v1_pilot_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    manifest = mod._adapt_numerical_boundary_v1_pilot_cases(
        numerical_boundary_v1_pilot_cases
    )
    requested_cases = [manifest[0], manifest[7], manifest[-1]]
    case_id_file = tmp_path / "g3-subset.txt"
    case_id_file.write_text(
        "\n".join(
            case.case_id for case in reversed(requested_cases)
        )
        + "\n",
        encoding="utf-8",
    )
    requested_ids = mod._read_case_ids(case_id_file)
    selected = mod._select_cases_by_id(
        manifest,
        requested_ids,
        benchmark_name="numerical-boundary-v1-pilot20",
    )
    assert selected == requested_cases

    duplicate_file = tmp_path / "g3-duplicate.txt"
    duplicate_file.write_text(
        f"{manifest[0].case_id}\n{manifest[0].case_id}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        mod._read_case_ids(duplicate_file)
    with pytest.raises(
        ValueError,
        match="Unknown case_id.*numerical-boundary-v1-pilot20",
    ):
        mod._select_cases_by_id(
            manifest,
            ["not-a-g3-pilot-case"],
            benchmark_name="numerical-boundary-v1-pilot20",
        )


def test_numerical_boundary_v1_name_manifest_count_and_profiles(
    numerical_boundary_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    args = mod._build_parser().parse_args(
        ["--benchmark", "numerical-boundary-v1"]
    )
    assert args.benchmark == "numerical-boundary-v1"
    assert len(numerical_boundary_v1_cases) == 300
    assert {
        profile_id: sum(
            case.profile_id == profile_id
            for case in numerical_boundary_v1_cases
        )
        for profile_id in ("G3a", "G3b", "G3c", "G3d", "G3e", "G3f")
    } == {
        "G3a": 50,
        "G3b": 50,
        "G3c": 50,
        "G3d": 50,
        "G3e": 50,
        "G3f": 50,
    }
    assert {
        degree: sum(
            case.degree == degree for case in numerical_boundary_v1_cases
        )
        for degree in (8, 12, 15, 20, 24)
    } == {8: 60, 12: 60, 15: 60, 20: 60, 24: 60}


def test_numerical_boundary_v1_reuses_pilot_execution_policy_and_resume(
    tmp_path,
    monkeypatch,
    numerical_boundary_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    selected = [
        next(
            case
            for case in numerical_boundary_v1_cases
            if case.profile_id == profile_id
        )
        for profile_id in ("G3a", "G3b", "G3c", "G3d", "G3e", "G3f")
    ]
    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_numerical_boundary_v1_cases",
        lambda global_seed: selected,
    )
    solver_calls = []

    def fake_staged_runner(manifest, **kwargs):
        case = list(manifest)[0]
        solver_calls.append((case, kwargs))
        return [
            _mock_stability_result(
                case,
                diagnostic_rank_lower_bound=(
                    99 if case.profile_id == "G3f" else case.true_nnz
                ),
            )
        ]

    monkeypatch.setattr(
        mod, "run_general_waring_pilot_benchmark", fake_staged_runner
    )
    timeout_calls = []

    def fake_timeout_case_runner(
        case,
        max_m,
        max_n,
        n_starts,
        retry_n_starts,
        residual_tol,
        adaptive_multistart,
        catalecticant_guided_pruning,
        optimizer_gtol,
        timeout_seconds,
        *,
        process_target=None,
    ):
        timeout_calls.append(timeout_seconds)
        return fake_staged_runner(
            [case],
            max_m=max_m,
            max_n=max_n,
            n_starts=n_starts,
            retry_n_starts=retry_n_starts,
            residual_tol=residual_tol,
            adaptive_multistart=adaptive_multistart,
            catalecticant_guided_pruning=catalecticant_guided_pruning,
            optimizer_gtol=optimizer_gtol,
        )[0]

    monkeypatch.setattr(
        mod, "_run_staged_case_with_timeout", fake_timeout_case_runner
    )
    case_id_file = tmp_path / "g3-formal-subset.txt"
    case_id_file.write_text(
        "\n".join(case.case_id for case in reversed(selected)) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "g3-formal"
    command = [
        "--benchmark",
        "numerical-boundary-v1",
        "--case-id-file",
        str(case_id_file),
        "--output-dir",
        str(output_dir),
    ]

    assert mod.main(command) == 0
    assert timeout_calls == [3600.0] * 6
    assert [case.case_id for case, _ in solver_calls] == [
        case.case_id for case in selected
    ]
    assert {
        case.profile_id: (kwargs["max_m"], kwargs["max_n"])
        for case, kwargs in solver_calls
    } == {
        "G3a": (3, 3),
        "G3b": (4, 4),
        "G3c": (4, 4),
        "G3d": (3, 3),
        "G3e": (5, 5),
        "G3f": (3, 3),
    }
    assert all(
        kwargs["n_starts"] == 8
        and kwargs["retry_n_starts"] == 16
        and kwargs["residual_tol"] == 1e-8
        and kwargs["optimizer_gtol"] == 1e-12
        and kwargs["catalecticant_guided_pruning"] is True
        and kwargs["adaptive_multistart"] is True
        for _, kwargs in solver_calls
    )

    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    with (output_dir / "results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert config["benchmark"] == "numerical-boundary-v1"
    assert config["case_count"] == 6
    assert config["max_m"] == 5
    assert config["max_n"] == 5
    assert config["initial_n_starts"] == 8
    assert config["retry_n_starts"] == 16
    assert config["optimizer_gtol"] == 1e-12
    assert config["residual_tol"] == 1e-8
    assert config["catalecticant_guided_pruning"] is True
    assert config["adaptive_multistart"] is True
    assert config["search_bound_policy"] == "case_metadata"
    assert config["case_timeout_seconds"] == 3600
    assert summary["solver_evaluable_count"] == 6
    assert summary["solver_success_count"] == 6
    assert summary["in_model_count"] == 5
    assert summary["in_model_success_count"] == 5
    assert summary["success_count"] == 5
    assert summary["total"] == 5
    assert summary["success_rate"] == 1.0
    assert summary["noisy_non_exact_boundary_count"] == 1
    assert summary["noisy_non_exact_boundary_success_count"] == 1
    assert len(rows) == 6
    g3f_rows = [row for row in rows if row["profile_id"] == "G3f"]
    assert len(g3f_rows) == 1
    g3f_row = g3f_rows[0]
    assert (
        g3f_row["evaluation_denominator_class"]
        == "noisy_non_exact_boundary"
    )
    assert g3f_row["support_recovery_evaluable"] == "False"
    assert g3f_row["diagnostic_rank_lower_bound"] == "99"
    g3f_source = next(
        case for case in selected if case.profile_id == "G3f"
    )
    assert g3f_row["noise_multiplier"] == str(g3f_source.noise_multiplier)
    assert g3f_row["target_noise_norm"] == str(g3f_source.target_noise_norm)
    assert g3f_row["coefficient_noise_norm"] == str(
        g3f_source.coefficient_noise_norm
    )
    assert g3f_row["clean_reference_available"] == "True"
    assert g3f_row["exact_planted_decomposition"] == "False"

    resumed_results = mod._read_results_csv(output_dir / "results.csv")
    resumed_g3f = next(
        result for result in resumed_results if result.profile_id == "G3f"
    )
    assert resumed_g3f.diagnostic_rank_lower_bound == 99
    assert resumed_g3f.support_recovery_evaluable is False

    assert mod.main(command) == 0
    assert len(solver_calls) == 6
    assert len(timeout_calls) == 6


def test_numerical_boundary_v1_formal_case_id_subset_is_canonical(
    tmp_path,
    numerical_boundary_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    manifest = mod._adapt_numerical_boundary_v1_pilot_cases(
        numerical_boundary_v1_cases
    )
    requested_cases = [manifest[0], manifest[173], manifest[-1]]
    case_id_file = tmp_path / "g3-formal-subset.txt"
    case_id_file.write_text(
        "\n".join(
            case.case_id for case in reversed(requested_cases)
        )
        + "\n",
        encoding="utf-8",
    )
    requested_ids = mod._read_case_ids(case_id_file)
    selected = mod._select_cases_by_id(
        manifest,
        requested_ids,
        benchmark_name="numerical-boundary-v1",
    )
    assert selected == requested_cases

    duplicate_file = tmp_path / "g3-formal-duplicate.txt"
    duplicate_file.write_text(
        f"{manifest[0].case_id}\n{manifest[0].case_id}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        mod._read_case_ids(duplicate_file)
    with pytest.raises(
        ValueError,
        match="Unknown case_id.*numerical-boundary-v1",
    ):
        mod._select_cases_by_id(
            manifest,
            ["not-a-g3-formal-case"],
            benchmark_name="numerical-boundary-v1",
        )


def test_structured_large_v1_case_id_file_is_canonical_and_hashed(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_structured_large_v1_cases()[:3]
    case_id_file = tmp_path / "pilot.txt"
    case_id_file.write_text(
        f"# deliberately reversed\n{cases[2].case_id}\n\n"
        f"  {cases[0].case_id}  \n",
        encoding="utf-8",
    )
    captured = {}

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_structured_large_v1_cases",
        lambda global_seed: cases,
    )
    monkeypatch.setattr(
        mod,
        "validate_double_vandermonde_structured_large_v1_manifest",
        lambda manifest: None,
    )

    def fake_resumable(manifest, **kwargs):
        captured["manifest"] = list(manifest)
        results = [_mock_stability_result(case) for case in manifest]
        mod._atomic_write_results_csv(results, kwargs["results_path"])
        return results

    monkeypatch.setattr(
        mod, "_run_resumable_stability_benchmark", fake_resumable
    )
    output_dir = tmp_path / "output"

    assert mod.main(
        [
            "--benchmark", "structured_large_v1",
            "--case-id-file", str(case_id_file),
            "--output-dir", str(output_dir),
        ]
    ) == 0

    selected = [cases[0], cases[2]]
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert captured["manifest"] == selected
    assert config["case_filter_type"] == "case_id_file"
    assert config["case_count"] == 2
    assert config["case_id_hash"] == mod._case_id_hash(selected)
    assert config["limit"] is None


def test_case_id_file_validation_and_canonical_identity(tmp_path) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_structured_large_v1_cases()[:3]
    valid_path = tmp_path / "valid.txt"
    valid_path.write_text(
        f"\n# comment\n {cases[2].case_id} \n{cases[0].case_id}\n",
        encoding="utf-8",
    )
    requested = mod._read_case_ids(valid_path)
    selected = mod._select_cases_by_id(cases, requested)
    assert requested == [cases[2].case_id, cases[0].case_id]
    assert selected == [cases[0], cases[2]]

    duplicate_path = tmp_path / "duplicate.txt"
    duplicate_path.write_text(
        f"{cases[0].case_id}\n{cases[0].case_id}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        mod._read_case_ids(duplicate_path)
    with pytest.raises(ValueError, match="Unknown case_id"):
        mod._select_cases_by_id(cases, ["not-an-official-case"])

    reordered = mod._select_cases_by_id(
        cases, [cases[0].case_id, cases[2].case_id]
    )
    changed = mod._select_cases_by_id(
        cases, [cases[0].case_id, cases[1].case_id]
    )
    assert mod._case_id_hash(selected) == mod._case_id_hash(reordered)
    assert mod._case_id_hash(selected) != mod._case_id_hash(changed)


def test_case_id_file_cli_scope_and_limit_are_rejected(tmp_path) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    case_id_file = tmp_path / "pilot.txt"
    case_id_file.write_text("placeholder\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        mod._build_parser().parse_args(
            ["--limit", "1", "--case-id-file", str(case_id_file)]
        )
    with pytest.raises(ValueError, match="structured_large_v1"):
        mod.main(["--benchmark", "stability", "--case-id-file", str(case_id_file)])


def test_case_id_file_resume_rejects_changed_subset(tmp_path) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    config = {key: None for key in mod._RESUME_CONFIG_KEYS}
    config.update(
        {
            "benchmark": "structured_large_v1",
            "case_count": 40,
            "global_seed": 2040,
            "case_filter_type": "case_id_file",
            "case_id_hash": "first-subset",
        }
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    changed = dict(config, case_id_hash="changed-subset")
    with pytest.raises(ValueError, match="case_id_hash"):
        mod._validate_resume_config(changed, config_path)


def test_structured_large_v1_runner_uses_each_case_search_bound(
    tmp_path,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    manifest = generate_double_vandermonde_structured_large_v1_cases()
    cases = [
        next(case for case in manifest if case.benchmark_layer == "A"),
        next(
            case
            for case in manifest
            if case.benchmark_layer == "F" and case.profile_id == "F4"
        ),
    ]
    calls = []

    def fake_batch(case_manifest, **kwargs):
        case = list(case_manifest)[0]
        calls.append((case.case_id, kwargs))
        return [_mock_stability_result(case)]

    results = mod._run_resumable_stability_benchmark(
        cases,
        results_path=tmp_path / "results.csv",
        max_m=5,
        max_n=5,
        n_starts=8,
        residual_tol=1e-8,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        use_case_search_bounds=True,
        batch_runner=fake_batch,
    )

    assert [result.case_id for result in results] == [
        case.case_id for case in cases
    ]
    assert [(kwargs["max_m"], kwargs["max_n"]) for _, kwargs in calls] == [
        (3, 3),
        (3, 4),
    ]
    assert all(
        kwargs["adaptive_multistart"] is True
        and kwargs["catalecticant_guided_pruning"] is True
        for _, kwargs in calls
    )


def test_comparison_cli_writes_both_solvers_and_resumes_serially(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_comparison_cases()[:2]
    expected = [
        _mock_comparison_result(cases[0]),
        _mock_comparison_result(cases[1], baseline_success=False),
    ]
    calls = []

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_comparison_cases",
        lambda global_seed: cases,
    )

    def fake_comparison_runner(manifest, **kwargs):
        case = list(manifest)[0]
        calls.append((case.case_id, kwargs))
        checkpoint_path = (
            tmp_path
            / "results"
            / "double_vandermonde_comparison_seed2033"
            / "results.csv"
        )
        with checkpoint_path.open(newline="", encoding="utf-8") as handle:
            checkpoint_rows = list(csv.DictReader(handle))
        assert len(checkpoint_rows) == len(calls) - 1
        return [expected[cases.index(case)]]

    monkeypatch.setattr(
        mod,
        "run_double_vandermonde_baseline_comparison",
        fake_comparison_runner,
    )
    monkeypatch.chdir(tmp_path)
    command = ["--benchmark", "comparison"]

    assert mod.main(command) == 0
    assert mod.main(command) == 0

    output_dir = (
        tmp_path / "results" / "double_vandermonde_comparison_seed2033"
    )
    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert [call[0] for call in calls] == [case.case_id for case in cases]
    assert all(call[1]["max_m"] == 3 for call in calls)
    assert all(call[1]["max_n"] == 3 for call in calls)
    assert all(call[1]["n_starts"] == 8 for call in calls)
    assert all(call[1]["residual_tol"] == 1e-8 for call in calls)
    assert config["benchmark"] == "comparison"
    assert config["global_seed"] == 2033
    assert config["case_count"] == 2
    assert config["workers"] == 1
    assert len(rows) == 2
    assert len({row["case_id"] for row in rows}) == 2
    assert rows[0]["double_vandermonde_success"] == "True"
    assert rows[0]["baseline_success"] == "True"
    assert rows[0]["rank_lower_bound"] == str(cases[0].true_nnz)
    assert rows[0]["double_vandermonde_rank_gap"] == "0"
    assert rows[0]["baseline_certified_optimal"] == "True"
    assert rows[1]["baseline_success"] == "False"
    assert rows[1]["baseline_failure_reason"] == "mock solver failure"
    assert summary["overall"]["double_vandermonde"]["success_rate"] == 1.0
    assert summary["overall"]["baseline"]["success_rate"] == 0.5
    assert summary["overall"]["rank_difference_counts"] == {"0": 1}
    assert set(summary["by_degree"]) == {str(cases[0].degree)}
    assert set(summary["by_structure_class"]) == {
        cases[0].structure_class
    }

    with pytest.raises(ValueError, match="configuration mismatch for max_m"):
        mod.main(["--benchmark", "comparison", "--max-m", "2"])
    assert len(calls) == 2


def test_ablation_cli_checkpoints_each_variant_and_resumes(
    tmp_path, monkeypatch
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_comparison_cases()[0]
    output_dir = (
        tmp_path / "results" / "double_vandermonde_ablation_seed2033"
    )
    lower_bound_calls = []
    first_calls = []

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_comparison_cases",
        lambda global_seed: [case],
    )

    def fake_bound(current_case):
        lower_bound_calls.append(current_case.case_id)
        return 2

    def metric(variant):
        available = variant != NO_PRUNING
        selected_m = 3 if variant == FIXED_GRID else (1 if available else None)
        selected_n = 3 if variant == FIXED_GRID else (2 if available else None)
        return DoubleVandermondeAblationVariantResult(
            variant=variant,
            available=available,
            success=available,
            recovered_nnz=2 if available else None,
            selected_m=selected_m,
            selected_n=selected_n,
            polynomial_residual=1e-12 if available else None,
            runtime_seconds=0.1 if available else 0.0,
            rank_lower_bound=2,
            rank_gap=0 if available else None,
            certified_optimal=available,
            failure_reason=None if available else "no pruning unavailable",
        )

    def interrupted_variant(current_case, variant, **kwargs):
        first_calls.append((current_case.case_id, variant, kwargs))
        if variant == FIXED_GRID:
            raise RuntimeError("simulated interruption")
        return metric(variant)

    monkeypatch.setattr(
        mod, "compute_double_vandermonde_ablation_rank_lower_bound", fake_bound
    )
    monkeypatch.setattr(
        mod,
        "benchmark_double_vandermonde_ablation_variant",
        interrupted_variant,
    )
    monkeypatch.chdir(tmp_path)
    command = ["--benchmark", "ablation"]

    with pytest.raises(RuntimeError, match="simulated interruption"):
        mod.main(command)

    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        partial_rows = list(csv.DictReader(handle))
    assert [row["variant"] for row in partial_rows] == [FULL, SINGLE_START]

    resumed_calls = []

    def resumed_variant(current_case, variant, **kwargs):
        resumed_calls.append((current_case.case_id, variant, kwargs))
        return metric(variant)

    monkeypatch.setattr(
        mod,
        "benchmark_double_vandermonde_ablation_variant",
        resumed_variant,
    )
    assert mod.main(command) == 0
    assert mod.main(command) == 0

    assert lower_bound_calls == [case.case_id]
    assert [call[1] for call in first_calls] == [
        FULL,
        SINGLE_START,
        FIXED_GRID,
    ]
    assert [call[1] for call in resumed_calls] == [FIXED_GRID, NO_PRUNING]
    assert all(call[2]["max_m"] == 3 for call in first_calls + resumed_calls)
    assert all(call[2]["max_n"] == 3 for call in first_calls + resumed_calls)
    assert all(
        call[2]["full_n_starts"] == 8
        for call in first_calls + resumed_calls
    )
    assert all(call[2]["fixed_m"] == 3 for call in first_calls + resumed_calls)
    assert all(call[2]["fixed_n"] == 3 for call in first_calls + resumed_calls)

    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert config["benchmark"] == "ablation"
    assert config["global_seed"] == 2033
    assert config["case_count"] == 1
    assert config["full_n_starts"] == 8
    assert config["single_start_n_starts"] == 1
    assert config["fixed_m"] == 3
    assert config["fixed_n"] == 3
    assert config["no_pruning_available"] is False
    assert [row["variant"] for row in rows] == [
        FULL,
        SINGLE_START,
        FIXED_GRID,
        NO_PRUNING,
    ]
    assert len({(row["case_id"], row["variant"]) for row in rows}) == 4
    assert rows[2]["selected_m"] == "3"
    assert rows[2]["selected_n"] == "3"
    assert rows[3]["available"] == "False"
    assert rows[3]["success"] == "False"
    assert summary["variants"][FULL]["success_rate"] == 1.0
    assert summary["variants"][SINGLE_START]["certified_optimal_rate"] == 1.0
    assert summary["variants"][FIXED_GRID]["median_recovered_nnz"] == 2.0
    assert summary["variants"][NO_PRUNING]["available_count"] == 0
    assert summary["no_pruning_available"] is False
    assert summary["relative_to_full"][SINGLE_START][
        "success_rate_delta"
    ] == 0.0

    with pytest.raises(ValueError, match="configuration mismatch for"):
        mod.main(["--benchmark", "ablation", "--n-starts", "4"])
    assert len(resumed_calls) == 2


def test_stability_cli_checkpoints_each_case_and_resumes_without_duplicates(
    tmp_path, monkeypatch, capsys
):
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_stability_cases()[:3]
    results = [
        _mock_stability_result(cases[0], runtime=0.1),
        _mock_stability_result(cases[1], success=False, runtime=0.2),
        _mock_stability_result(cases[2], runtime=0.3),
    ]
    output_dir = tmp_path / "stability"
    first_run_ids = []

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_stability_cases",
        lambda global_seed: cases,
    )

    def interrupted_run(manifest, **kwargs):
        case = list(manifest)[0]
        first_run_ids.append(case.case_id)
        if case is cases[2]:
            raise RuntimeError("simulated interruption")
        checkpoint_path = output_dir / "results.csv"
        with checkpoint_path.open(newline="", encoding="utf-8") as handle:
            checkpoint_rows = list(csv.DictReader(handle))
        assert len(checkpoint_rows) == len(first_run_ids) - 1
        return [results[cases.index(case)]]

    monkeypatch.setattr(
        mod, "run_double_vandermonde_stability_benchmark", interrupted_run
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        mod.main(
            [
                "--benchmark", "stability",
                "--output-dir", str(output_dir),
            ]
        )

    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        interrupted_rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in interrupted_rows] == [
        cases[0].case_id,
        cases[1].case_id,
    ]
    assert interrupted_rows[1]["success"] == "False"

    resumed_ids = []

    def resumed_run(manifest, **kwargs):
        case = list(manifest)[0]
        resumed_ids.append(case.case_id)
        return [results[cases.index(case)]]

    monkeypatch.setattr(
        mod, "run_double_vandermonde_stability_benchmark", resumed_run
    )
    assert mod.main(
        [
            "--benchmark", "stability",
            "--output-dir", str(output_dir),
        ]
    ) == 0

    assert resumed_ids == [cases[2].case_id]
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        final_rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in final_rows] == [
        case.case_id for case in cases
    ]
    assert len({row["case_id"] for row in final_rows}) == 3
    assert final_rows[1]["success"] == "False"
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["total"] == 3
    assert summary["overall"]["success_count"] == 2
    output = capsys.readouterr().out
    assert "Resuming with 2/3 cases already completed" in output
    assert f"[ 3/3] {cases[2].case_id}: success" in output
    assert "runtime=0.300s" in output


def test_stability_cli_rejects_resume_with_mismatched_config(
    tmp_path, monkeypatch
):
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_stability_cases()[0]
    result = _mock_stability_result(case)
    output_dir = tmp_path / "stability"
    run_count = 0

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_stability_cases",
        lambda global_seed: [case],
    )

    def fake_run(manifest, **kwargs):
        nonlocal run_count
        run_count += 1
        return [result]

    monkeypatch.setattr(
        mod, "run_double_vandermonde_stability_benchmark", fake_run
    )
    assert mod.main(
        [
            "--benchmark", "stability",
            "--output-dir", str(output_dir),
        ]
    ) == 0

    with pytest.raises(ValueError, match="configuration mismatch for max_m"):
        mod.main(
            [
                "--benchmark", "stability",
                "--max-m", "2",
                "--output-dir", str(output_dir),
            ]
        )
    assert run_count == 1


def test_stability_parallel_results_match_serial_results(
    tmp_path, monkeypatch
):
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_stability_cases()[:4]
    expected = {
        case.case_id: _mock_stability_result(
            case,
            runtime=0.1 * (index + 1),
        )
        for index, case in enumerate(cases)
    }

    def fake_serial(manifest, **kwargs):
        case = list(manifest)[0]
        return [expected[case.case_id]]

    def fake_worker(case, max_m, max_n, n_starts, residual_tol):
        return expected[case.case_id]

    monkeypatch.setattr(
        mod, "run_double_vandermonde_stability_benchmark", fake_serial
    )
    monkeypatch.setattr(mod, "_run_stability_case_worker", fake_worker)

    serial = mod._run_resumable_stability_benchmark(
        cases,
        results_path=tmp_path / "serial.csv",
        max_m=3,
        max_n=3,
        n_starts=8,
        residual_tol=1e-8,
        workers=1,
    )
    parallel = mod._run_resumable_stability_benchmark(
        cases,
        results_path=tmp_path / "parallel.csv",
        max_m=3,
        max_n=3,
        n_starts=8,
        residual_tol=1e-8,
        workers=3,
        executor_factory=ThreadPoolExecutor,
    )

    assert parallel == serial
    with (tmp_path / "parallel.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == [case.case_id for case in cases]
    assert len({row["case_id"] for row in rows}) == len(cases)


def test_stability_parallel_resume_and_worker_failure_are_isolated(
    tmp_path, monkeypatch
):
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = generate_double_vandermonde_stability_cases()[:4]
    results_path = tmp_path / "parallel-resume.csv"
    completed = _mock_stability_result(cases[0], runtime=0.1)
    mod._atomic_write_results_csv([completed], results_path)
    submitted = []

    def fake_worker(case, max_m, max_n, n_starts, residual_tol):
        submitted.append(case.case_id)
        if case is cases[2]:
            raise RuntimeError("simulated worker crash")
        return _mock_stability_result(case, runtime=0.2)

    monkeypatch.setattr(mod, "_run_stability_case_worker", fake_worker)
    results = mod._run_resumable_stability_benchmark(
        cases,
        results_path=results_path,
        max_m=3,
        max_n=3,
        n_starts=8,
        residual_tol=1e-8,
        workers=2,
        executor_factory=ThreadPoolExecutor,
    )

    assert set(submitted) == {case.case_id for case in cases[1:]}
    assert cases[0].case_id not in submitted
    assert [result.case_id for result in results] == [
        case.case_id for case in cases
    ]
    assert results[2].success is False
    assert results[2].failure_reason == "RuntimeError: simulated worker crash"
    assert results[1].success is True
    assert results[3].success is True
    with results_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == [case.case_id for case in cases]
    assert len({row["case_id"] for row in rows}) == len(cases)


def test_stability_cli_passes_workers_to_resumable_runner(
    tmp_path, monkeypatch
):
    mod = _load_example("run_double_vandermonde_benchmark")
    case = generate_double_vandermonde_stability_cases()[0]
    result = _mock_stability_result(case)
    captured = {}

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_stability_cases",
        lambda global_seed: [case],
    )

    def fake_resumable(manifest, **kwargs):
        captured["manifest"] = manifest
        captured["kwargs"] = kwargs
        mod._atomic_write_results_csv([result], kwargs["results_path"])
        return [result]

    monkeypatch.setattr(
        mod, "_run_resumable_stability_benchmark", fake_resumable
    )
    assert mod.main(
        [
            "--benchmark", "stability",
            "--workers", "3",
            "--output-dir", str(tmp_path),
        ]
    ) == 0

    assert captured["manifest"] == [case]
    assert captured["kwargs"]["workers"] == 3
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["workers"] == 3


def test_scale_stress_v1_cli_accepts_locked_fixed_policy(
    tmp_path, monkeypatch, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    args = mod._build_parser().parse_args(["--benchmark", "scale-stress-v1"])
    assert args.benchmark == "scale-stress-v1"
    captured = {}

    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_scale_stress_v1_cases",
        lambda global_seed: scale_stress_v1_cases,
    )

    def fake_runner(cases, **kwargs):
        captured["cases"] = cases
        captured["kwargs"] = kwargs
        return [], {
            "attempted_total": 0,
            "skipped_total": 80,
            "success_count": 0,
        }

    monkeypatch.setattr(mod, "_run_scale_stress_v1_benchmark", fake_runner)
    assert mod.main(
        [
            "--benchmark",
            "scale-stress-v1",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0
    assert len(captured["cases"]) == 80
    kwargs = captured["kwargs"]
    assert kwargs["n_starts"] == 8
    assert kwargs["case_timeout_seconds"] == 600.0
    assert kwargs["workers"] == 16
    assert kwargs["residual_tol"] == 1e-8
    assert kwargs["optimizer_gtol"] == 1e-12
    assert kwargs["adaptive_multistart"] is True
    assert kwargs["catalecticant_guided_pruning"] is True
    assert kwargs["execution_scope"] == "full"
    assert kwargs["full_manifest"] == scale_stress_v1_cases
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["retry_n_starts"] is None
    assert config["planned_total"] == 80
    assert config["execution_scope"] == "full"
    assert config["search_bound_policy"] == (
        "profile_fixed_candidate_grid_BCD_auto_grid_AE"
    )
    assert config["profile_execution_modes"] == {
        "A": "automatic_grid",
        "B": "fixed_candidate_grid",
        "C": "fixed_candidate_grid",
        "D": "fixed_candidate_grid",
        "E": "automatic_grid",
    }


@pytest.mark.parametrize(
    "extra_args,match",
    [
        (["--n-starts", "16"], "requires --n-starts 8"),
        (["--retry-n-starts", "16"], "does not support staged retry"),
        (["--case-timeout-seconds", "601"], "requires.*600"),
        (["--max-m", "12"], "candidate-grid/search metadata"),
        (["--limit", "1"], "requires --case-id-file"),
    ],
)
def test_scale_stress_v1_cli_rejects_policy_drift(
    tmp_path, extra_args, match
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    with pytest.raises(ValueError, match=match):
        mod.main(
            [
                "--benchmark",
                "scale-stress-v1",
                "--output-dir",
                str(tmp_path),
                *extra_args,
            ]
        )


def test_scale_stress_case_id_subset_is_canonical_and_disables_full_stopping(
    tmp_path, monkeypatch, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    requested = [scale_stress_v1_cases[5], scale_stress_v1_cases[0]]
    case_id_file = tmp_path / "cases.txt"
    case_id_file.write_text(
        "\n".join(case.case_id for case in requested), encoding="utf-8"
    )
    captured = {}
    monkeypatch.setattr(
        mod,
        "generate_double_vandermonde_scale_stress_v1_cases",
        lambda global_seed: scale_stress_v1_cases,
    )

    def fake_runner(cases, **kwargs):
        captured["ids"] = [case.case_id for case in cases]
        captured["scope"] = kwargs["execution_scope"]
        return [], {
            "attempted_total": 0,
            "skipped_total": 0,
            "success_count": 0,
        }

    monkeypatch.setattr(mod, "_run_scale_stress_v1_benchmark", fake_runner)
    assert mod.main(
        [
            "--benchmark",
            "scale-stress-v1",
            "--case-id-file",
            str(case_id_file),
            "--workers",
            "2",
            "--output-dir",
            str(tmp_path / "output"),
        ]
    ) == 0
    assert captured["ids"] == [
        scale_stress_v1_cases[0].case_id,
        scale_stress_v1_cases[5].case_id,
    ]
    assert captured["scope"] == "subset"


def test_scale_stress_case_id_file_rejects_duplicate_and_unknown_ids(
    tmp_path, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    duplicate_file = tmp_path / "duplicate.txt"
    duplicate_file.write_text(
        f"{scale_stress_v1_cases[0].case_id}\n"
        f"{scale_stress_v1_cases[0].case_id}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        mod._read_case_ids(duplicate_file)

    with pytest.raises(ValueError, match="Unknown case_id"):
        mod._select_cases_by_id(
            scale_stress_v1_cases,
            ["ssv1_unknown"],
            benchmark_name="scale-stress-v1",
        )


def test_scale_stress_fixed_timeout_early_return_timeout_and_worker_error(
    scale_stress_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    before = {process.pid for process in mp.active_children()}
    early = mod._run_fixed_case_with_timeout(
        scale_stress_v1_cases[0],
        4,
        4,
        8,
        1e-8,
        True,
        True,
        1e-12,
        5.0,
        process_target=_scale_timeout_test_process_entry,
    )
    assert early.success is True

    slow_case = next(
        case
        for case in scale_stress_v1_cases
        if case.profile_id == "A"
        and case.scale_level == "d024"
        and case.replicate == 1
    )
    timed_out = mod._run_fixed_case_with_timeout(
        slow_case,
        4,
        4,
        8,
        1e-8,
        True,
        True,
        1e-12,
        0.05,
        process_target=_scale_timeout_test_process_entry,
    )
    assert timed_out.failure_reason == "case_timeout"
    assert timed_out.runtime_seconds >= 0.05

    error_case = next(
        case
        for case in scale_stress_v1_cases
        if case.profile_id == "A"
        and case.scale_level == "d024"
        and case.replicate == 2
    )
    worker_error = mod._run_fixed_case_with_timeout(
        error_case,
        4,
        4,
        8,
        1e-8,
        True,
        True,
        1e-12,
        5.0,
        process_target=_scale_timeout_test_process_entry,
    )
    assert worker_error.failure_reason != "case_timeout"
    assert mod._classify_scale_stress_outcome(worker_error) == "runner_error"
    assert {process.pid for process in mp.active_children()} == before


def test_scale_stress_level_barrier_checkpoint_resume_and_stopping(
    tmp_path, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    mini_manifest = [
        case
        for case in scale_stress_v1_cases
        if case.profile_id == "A" and case.level_code in {1, 2}
    ]
    calls = []

    def fake_fixed_runner(case, *args, **kwargs):
        del args, kwargs
        calls.append(case.scale_level)
        if case.level_code == 1 and case.replicate in {0, 1}:
            return mod._case_timeout_failure_result(case, 600.0, 600.0)
        return _mock_stability_result(case, runtime=1.0)

    results_path = tmp_path / "results.csv"
    summary_path = tmp_path / "summary.json"
    records, summary = mod._run_scale_stress_v1_benchmark(
        mini_manifest,
        full_manifest=mini_manifest,
        results_path=results_path,
        summary_path=summary_path,
        execution_scope="full",
        workers=3,
        n_starts=8,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        case_timeout_seconds=600.0,
        fixed_case_runner=fake_fixed_runner,
    )
    assert calls == ["d024"] * 3
    assert len(records) == 3
    assert summary["attempted_total"] == 3
    assert summary["skipped_total"] == 3
    assert summary["planned_total"] == 6
    assert summary["planned_total"] == (
        summary["attempted_total"] + summary["skipped_total"]
    )
    assert summary["profiles"][0]["planned_count"] == 6
    assert summary["difficulties"][0]["attempted_count"] == 3
    assert all(
        item["reason"] == "skipped_due_to_stopping_rule"
        for item in summary["skipped_cases"]
    )
    assert all(
        item["stopping_reason"] == "at_least_two_normal_case_timeouts"
        for item in summary["skipped_cases"]
    )
    with results_path.open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    assert all(row["execution_status"] == "attempted" for row in csv_rows)

    def unexpected_runner(*args, **kwargs):
        raise AssertionError("resume submitted a completed or skipped case")

    resumed, resumed_summary = mod._run_scale_stress_v1_benchmark(
        mini_manifest,
        full_manifest=mini_manifest,
        results_path=results_path,
        summary_path=summary_path,
        execution_scope="full",
        workers=3,
        n_starts=8,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        case_timeout_seconds=600.0,
        fixed_case_runner=unexpected_runner,
    )
    assert resumed == records
    assert resumed_summary["skipped_total"] == 3


def test_scale_stress_subset_does_not_apply_full_stopping(
    tmp_path, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    mini_manifest = [
        case
        for case in scale_stress_v1_cases
        if case.profile_id == "A" and case.level_code in {1, 2}
    ]
    selected = [mini_manifest[0], mini_manifest[3]]
    calls = []

    def fake_timeout(case, *args, **kwargs):
        del args, kwargs
        calls.append(case.case_id)
        return mod._case_timeout_failure_result(case, 600.0, 600.0)

    _, summary = mod._run_scale_stress_v1_benchmark(
        selected,
        full_manifest=mini_manifest,
        results_path=tmp_path / "results.csv",
        summary_path=tmp_path / "summary.json",
        execution_scope="subset",
        workers=2,
        n_starts=8,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        case_timeout_seconds=600.0,
        fixed_case_runner=fake_timeout,
    )
    assert calls == [case.case_id for case in selected]
    assert summary["execution_scope"] == "subset"
    assert summary["skipped_total"] == 0


def test_scale_stress_runner_uses_each_case_search_bounds_with_fixed_eight(
    tmp_path, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    selected = [
        next(
            case
            for case in scale_stress_v1_cases
            if case.profile_id == profile_id
        )
        for profile_id in ("A", "B", "C", "D", "E")
    ]
    observed = {}

    def fake_runner(case, max_m, max_n, n_starts, *args, **kwargs):
        del args, kwargs
        observed[case.case_id] = (max_m, max_n, n_starts)
        return _mock_stability_result(case)

    mod._run_scale_stress_v1_benchmark(
        selected,
        full_manifest=scale_stress_v1_cases,
        results_path=tmp_path / "results.csv",
        summary_path=tmp_path / "summary.json",
        execution_scope="subset",
        workers=5,
        n_starts=8,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        adaptive_multistart=True,
        catalecticant_guided_pruning=True,
        case_timeout_seconds=600.0,
        fixed_case_runner=fake_runner,
    )
    assert observed == {
        case.case_id: (case.search_max_m, case.search_max_n, 8)
        for case in selected
    }


def test_scale_stress_routes_only_bcd_to_fixed_candidate_grid(
    scale_stress_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = {
        profile_id: next(
            case
            for case in scale_stress_v1_cases
            if case.profile_id == profile_id
        )
        for profile_id in ("A", "B", "C", "D", "E")
    }

    assert mod._scale_stress_v1_process_target(cases["A"]) is None
    assert mod._scale_stress_v1_process_target(cases["E"]) is None
    for profile_id in ("B", "C", "D"):
        assert mod._scale_stress_v1_process_target(cases[profile_id]) is (
            mod._timed_scale_stress_fixed_grid_process_entry
        )

    sentinel = lambda *args, **kwargs: None
    assert mod._scale_stress_v1_process_target(
        cases["B"], override=sentinel
    ) is sentinel


def test_scale_stress_summary_excludes_runner_error_from_runtime_population(
    scale_stress_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    cases = scale_stress_v1_cases[:3]
    success = mod._scale_stress_result_record(
        cases[0], _mock_stability_result(cases[0], runtime=10.0)
    )
    timeout = mod._scale_stress_result_record(
        cases[1], mod._case_timeout_failure_result(cases[1], 600.0, 600.0)
    )
    runner_error = mod._scale_stress_result_record(
        cases[2],
        mod._parallel_worker_failure_result(
            cases[2], RuntimeError("worker crash"), 999.0
        ),
    )
    statistics = mod._scale_stress_runtime_statistics(
        [success, timeout, runner_error]
    )
    assert statistics["runtime_p50"] == pytest.approx(305.0)
    assert statistics["runtime_max"] == 600.0
    reason = mod._scale_stress_stopping_reason(
        cases,
        [success, timeout, runner_error],
        None,
    )
    assert reason is None
    outcomes = mod._scale_stress_outcome_statistics(
        [success, timeout, runner_error]
    )
    assert outcomes["attempted_count"] == 3
    assert outcomes["success_rate_attempted"] == pytest.approx(1 / 3)
    assert outcomes["completed_solver_count"] == 1
    assert outcomes["success_rate_completed_solver"] == 1.0
    assert runner_error.failure_stage == "runner"
    assert timeout.failure_stage == "runner_budget"


def test_scale_stress_runner_preserves_profile_d_pair_metadata(
    scale_stress_v1_cases,
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    case = next(case for case in scale_stress_v1_cases if case.profile_id == "D")
    record = mod._scale_stress_result_record(case, _mock_stability_result(case))
    assert record.paired_group_id == case.paired_group_id
    assert record.paired_identity_index == case.paired_identity_index
    assert record.planted_seed == case.planted_seed
    assert record.search_scale_level == case.search_scale_level
    assert (record.search_max_m, record.search_max_n) == (
        case.search_max_m,
        case.search_max_n,
    )


def test_scale_stress_runner_halts_after_current_level_runner_errors(
    tmp_path, scale_stress_v1_cases
) -> None:
    mod = _load_example("run_double_vandermonde_benchmark")
    mini_manifest = [
        case
        for case in scale_stress_v1_cases
        if case.profile_id == "A" and case.level_code in {1, 2}
    ]
    calls = []

    def failing_runner(case, *args, **kwargs):
        del args, kwargs
        calls.append(case.scale_level)
        return mod._parallel_worker_failure_result(
            case,
            RuntimeError("synthetic infrastructure error"),
            0.1,
        )

    results_path = tmp_path / "results.csv"
    summary_path = tmp_path / "summary.json"
    with pytest.raises(RuntimeError, match="infrastructure halt"):
        mod._run_scale_stress_v1_benchmark(
            mini_manifest,
            full_manifest=mini_manifest,
            results_path=results_path,
            summary_path=summary_path,
            execution_scope="full",
            workers=3,
            n_starts=8,
            residual_tol=1e-8,
            optimizer_gtol=1e-12,
            adaptive_multistart=True,
            catalecticant_guided_pruning=True,
            case_timeout_seconds=600.0,
            fixed_case_runner=failing_runner,
        )
    assert calls == ["d024"] * 3
    with results_path.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["execution_status"] == "infrastructure_halt"
    assert summary["runner_error_count"] == 3
