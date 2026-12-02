"""Targeted regression tests for configurable nonlinear optimizer gtol."""

import importlib.util
import inspect
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from ternary_waring.double_vandermonde_sparse import variable_projection
from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkResult,
    generate_general_waring_pilot_benchmark_cases,
)
from ternary_waring.double_vandermonde_sparse.mn_search import (
    solve_double_vandermonde_auto_mn,
)
from ternary_waring.double_vandermonde_sparse.multistart import (
    solve_varpro_pruning_multistart,
)
from ternary_waring.double_vandermonde_sparse.solver import (
    solve_double_vandermonde_polynomial,
    solve_double_vandermonde_polynomial_auto_init,
    solve_double_vandermonde_sparse,
)
from ternary_waring.double_vandermonde_sparse.variable_projection import (
    prune_support_with_variable_projection,
    update_bc_variable_projection,
)
from ternary_waring.synthetic import generate_waring_polynomial


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = PROJECT_ROOT / "examples" / "run_double_vandermonde_benchmark.py"
POLYNOMIAL = generate_waring_polynomial(3, [1.0], [(1.0, 0.0, 0.0)])


def _load_cli():
    name = "double_vandermonde_optimizer_gtol_cli_test"
    spec = importlib.util.spec_from_file_location(name, CLI_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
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
        polynomial_residual=1e-13,
        runtime_seconds=0.01,
        successful_grid_count=1,
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message="mock success",
        rank_lower_bound=case.true_nnz,
        rank_gap=0,
        certified_optimal=True,
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
        selected_grid_matches_matching_grid=True,
    )


def test_all_required_python_interfaces_default_to_baseline_gtol() -> None:
    functions = (
        update_bc_variable_projection,
        prune_support_with_variable_projection,
        solve_varpro_pruning_multistart,
        solve_double_vandermonde_sparse,
        solve_double_vandermonde_polynomial,
        solve_double_vandermonde_polynomial_auto_init,
        solve_double_vandermonde_auto_mn,
    )
    for function in functions:
        assert inspect.signature(function).parameters["optimizer_gtol"].default == 1e-8


@pytest.mark.parametrize("optimizer_gtol", (1e-10, 1e-12))
def test_custom_gtol_reaches_scipy_through_complete_public_chain(
    monkeypatch, optimizer_gtol
) -> None:
    received = []
    original = variable_projection.least_squares

    def observing_least_squares(*args, **kwargs):
        received.append(kwargs["gtol"])
        return original(*args, **kwargs)

    monkeypatch.setattr(variable_projection, "least_squares", observing_least_squares)
    result = solve_double_vandermonde_auto_mn(
        POLYNOMIAL,
        1,
        1,
        n_starts=1,
        optimizer_gtol=optimizer_gtol,
    )
    assert result.success
    assert received
    assert set(received) == {optimizer_gtol}


def test_default_and_explicit_baseline_gtol_are_equivalent() -> None:
    implicit = solve_double_vandermonde_auto_mn(POLYNOMIAL, 1, 1, n_starts=1)
    explicit = solve_double_vandermonde_auto_mn(
        POLYNOMIAL, 1, 1, n_starts=1, optimizer_gtol=1e-8
    )
    assert implicit.success == explicit.success
    assert (implicit.selected_m, implicit.selected_n) == (
        explicit.selected_m,
        explicit.selected_n,
    )
    assert implicit.nnz == explicit.nnz
    np.testing.assert_array_equal(implicit.b, explicit.b)
    np.testing.assert_array_equal(implicit.c, explicit.c)
    np.testing.assert_array_equal(implicit.Gamma, explicit.Gamma)
    assert implicit.residual_norm == explicit.residual_norm
    assert implicit.polynomial_residual == explicit.polynomial_residual


@pytest.mark.parametrize("invalid", (0.0, -1e-8, np.nan, np.inf))
def test_invalid_optimizer_gtol_is_rejected_by_public_api(invalid) -> None:
    with pytest.raises(ValueError, match="optimizer_gtol"):
        solve_double_vandermonde_auto_mn(
            POLYNOMIAL, 1, 1, n_starts=1, optimizer_gtol=invalid
        )


def test_cli_forwards_and_records_optimizer_gtol(tmp_path, monkeypatch) -> None:
    cli = _load_cli()
    case = generate_general_waring_pilot_benchmark_cases()[0]
    result = _mock_result(case)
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
            "--optimizer-gtol",
            "1e-10",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0

    assert captured["manifest"] == [case]
    assert captured["kwargs"]["optimizer_gtol"] == 1e-10
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert config["optimizer_gtol"] == 1e-10
    assert summary["optimizer_gtol"] == 1e-10


def test_parallel_worker_forwards_custom_optimizer_gtol(
    tmp_path, monkeypatch
) -> None:
    cli = _load_cli()
    cases = generate_general_waring_pilot_benchmark_cases()[:2]
    received = []

    def fake_worker(
        case,
        max_m,
        max_n,
        n_starts,
        residual_tol,
        adaptive_multistart=False,
        catalecticant_guided_pruning=False,
        optimizer_gtol=1e-8,
    ):
        received.append(optimizer_gtol)
        return _mock_result(case)

    monkeypatch.setattr(cli, "_run_stability_case_worker", fake_worker)
    results = cli._run_resumable_stability_benchmark(
        cases,
        results_path=tmp_path / "results.csv",
        max_m=3,
        max_n=3,
        n_starts=8,
        residual_tol=1e-8,
        optimizer_gtol=1e-10,
        workers=2,
        executor_factory=ThreadPoolExecutor,
    )

    assert len(results) == len(cases)
    assert received == [1e-10] * len(cases)


def test_resume_accepts_legacy_default_and_rejects_changed_gtol(tmp_path) -> None:
    cli = _load_cli()
    current = {key: None for key in cli._RESUME_CONFIG_KEYS}
    current["optimizer_gtol"] = 1e-8
    legacy = dict(current)
    legacy.pop("optimizer_gtol")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(legacy), encoding="utf-8")
    cli._validate_resume_config(current, config_path)

    current["optimizer_gtol"] = 1e-10
    with pytest.raises(ValueError, match="optimizer_gtol"):
        cli._validate_resume_config(current, config_path)

    config_path.write_text(json.dumps(current), encoding="utf-8")
    cli._validate_resume_config(current, config_path)
    changed = dict(current, optimizer_gtol=1e-12)
    with pytest.raises(ValueError, match="optimizer_gtol"):
        cli._validate_resume_config(changed, config_path)


@pytest.mark.parametrize("value", ("0", "-1e-8", "nan", "inf"))
def test_cli_rejects_invalid_optimizer_gtol(value) -> None:
    cli = _load_cli()
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["--optimizer-gtol", value])
