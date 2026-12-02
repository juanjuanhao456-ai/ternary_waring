"""Targeted tests for the general-Waring initialization coverage diagnostic."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_general_waring_initialization_coverage.py"
)


def _load_module():
    name = "diagnose_general_waring_initialization_coverage_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _record(module, case, index, *, success=False, nnz=None, residual=None):
    error = float(index + 1)
    return module.InitializationCoverageResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        case_seed=case.case_seed,
        start_index=index,
        initial_b=tuple(case.beta_values),
        initial_c=tuple(case.gamma_values),
        initial_b_error=error,
        initial_c_error=error,
        joint_node_error=error,
        success=success,
        final_nnz=case.planted_term_count if nnz is None else nnz,
        moment_residual=(1.0 / (index + 1) if residual is None else residual),
        polynomial_residual=(1.0 / (index + 1) if residual is None else residual),
        final_node_error=error / 10,
        runtime_seconds=0.01,
    )


def test_selects_exactly_two_remaining_failures() -> None:
    module = _load_module()
    cases = module.select_remaining_failure_cases()
    assert len(cases) == 2
    assert [case.case_id for case in cases] == list(
        module.REMAINING_FAILURE_CASE_IDS
    )
    assert [(case.degree, case.planted_term_count) for case in cases] == [
        (12, 4),
        (15, 3),
    ]


def test_initialization_matching_is_permutation_invariant() -> None:
    module = _load_module()
    case = module.select_remaining_failure_cases()[0]
    permutation = np.asarray([2, 0, 3, 1])
    b_error, c_error, joint_error = module.initialization_errors(
        case,
        case.beta_values[permutation],
        case.gamma_values[permutation[::-1]],
    )
    assert b_error == 0.0
    assert c_error == 0.0
    assert joint_error == 0.0


def test_initialization_prefixes_are_exactly_consistent() -> None:
    module = _load_module()
    for case in module.select_remaining_failure_cases():
        module.assert_initialization_prefix_consistency(case)
        starts_8 = module.generate_initial_bc(
            case.planted_term_count,
            case.planted_term_count,
            n_starts=8,
            seed=case.case_seed,
            scale=module.INIT_SCALE,
        )
        starts_64 = module.generate_initial_bc(
            case.planted_term_count,
            case.planted_term_count,
            n_starts=64,
            seed=case.case_seed,
            scale=module.INIT_SCALE,
        )
        for index in range(8):
            np.testing.assert_array_equal(starts_8[index][0], starts_64[index][0])
            np.testing.assert_array_equal(starts_8[index][1], starts_64[index][1])


def test_each_start_uses_frozen_solver_configuration(monkeypatch) -> None:
    module = _load_module()
    case = module.select_remaining_failure_cases()[1]
    calls = []

    def fake_solver(poly, initial_b, initial_c, **kwargs):
        calls.append((poly, initial_b.copy(), initial_c.copy(), kwargs.copy()))
        return SimpleNamespace(
            success=False,
            nnz=case.planted_term_count**2,
            residual_norm=1e-3,
            polynomial_residual=1e-2,
            b=initial_b.copy(),
            c=initial_c.copy(),
        )

    monkeypatch.setattr(module, "solve_double_vandermonde_polynomial", fake_solver)
    initial_b = case.beta_values.copy()
    initial_c = case.gamma_values.copy()
    original_coefficients = case.polynomial.normalized_vector()
    result = module._run_initialization(case, 7, initial_b, initial_c)

    assert len(calls) == 1
    poly, received_b, received_c, kwargs = calls[0]
    assert poly is case.polynomial
    np.testing.assert_array_equal(received_b, initial_b)
    np.testing.assert_array_equal(received_c, initial_c)
    assert kwargs == {
        "residual_tol": 1e-8,
        "n_starts": 1,
        "seed": case.case_seed,
        "optimizer_gtol": 1e-12,
    }
    assert result.start_index == 7
    np.testing.assert_array_equal(
        case.polynomial.normalized_vector(), original_coefficients
    )


def test_prefix_summary_uses_current_candidate_rule_and_first_success() -> None:
    module = _load_module()
    case = module.select_remaining_failure_cases()[0]
    records = [_record(module, case, index) for index in range(8)]
    records[2] = _record(module, case, 2, success=True, nnz=5, residual=1e-12)
    records[5] = _record(module, case, 5, success=True, nnz=4, residual=1e-9)
    records[7] = _record(module, case, 7, success=True, nnz=4, residual=1e-11)

    stage = module.summarize_prefix(records, 8, rank_lower_bound=4)
    assert stage.success is True
    assert stage.certified_success is True
    assert stage.first_success_start_index == 2
    assert stage.best_start_index == 7
    assert stage.minimum_initial_joint_node_error == 1.0


def test_run_executes_64_unique_starts_once_and_builds_four_stages(
    monkeypatch,
) -> None:
    module = _load_module()
    case = module.select_remaining_failure_cases()[1]
    executed = []
    monkeypatch.setattr(module, "assert_initialization_prefix_consistency", lambda _: None)

    def fake_run(active_case, index, initial_b, initial_c):
        del initial_b, initial_c
        executed.append(index)
        return _record(
            module,
            active_case,
            index,
            success=index == 31,
            nnz=active_case.planted_term_count,
            residual=1e-12 if index == 31 else 1e-3,
        )

    monkeypatch.setattr(module, "_run_initialization", fake_run)
    monkeypatch.setattr(
        module,
        "catalecticant_rank_lower_bound",
        lambda poly: (case.planted_term_count, {}),
    )
    captured_auto = {}

    def fake_auto(poly, max_m, max_n, **kwargs):
        captured_auto.update(
            {"poly": poly, "max_m": max_m, "max_n": max_n, **kwargs}
        )
        return SimpleNamespace(
            success=True,
            selected_m=case.planted_term_count,
            selected_n=case.planted_term_count,
            nnz=case.planted_term_count,
            residual_norm=1e-12,
            polynomial_residual=1e-13,
            grid_history=[{"evaluated": False}, {"evaluated": True}],
        )

    monkeypatch.setattr(module, "solve_double_vandermonde_auto_mn", fake_auto)
    records, stages, auto_result = module.run_case_coverage(case)

    assert executed == list(range(64))
    assert len(set(executed)) == 64
    assert len(records) == 64
    assert [stage.cumulative_starts for stage in stages] == [8, 16, 32, 64]
    assert [stage.success for stage in stages] == [False, False, True, True]
    assert stages[2].first_success_start_index == 31
    assert auto_result.success is True
    assert auto_result.evaluated_grid_count == 1
    assert captured_auto["poly"] is case.polynomial
    assert (captured_auto["max_m"], captured_auto["max_n"]) == (
        case.search_max_m,
        case.search_max_n,
    )
    assert captured_auto["n_starts"] == 64
    assert captured_auto["seed"] == case.case_seed
    assert captured_auto["init_scale"] == 1.0
    assert captured_auto["residual_tol"] == 1e-8
    assert captured_auto["rank_lower_bound"] == case.planted_term_count
    assert captured_auto["catalecticant_guided_pruning"] is True
    assert captured_auto["adaptive_multistart"] is False
    assert captured_auto["optimizer_gtol"] == 1e-12


def test_summary_reports_rescue_and_nearest_initialization() -> None:
    module = _load_module()
    case = module.select_remaining_failure_cases()[0]
    records = [
        _record(module, case, index, success=index == 9, residual=1e-12 if index == 9 else 1e-3)
        for index in range(64)
    ]
    stages = [
        module.summarize_prefix(records, count, case.planted_term_count)
        for count in module.START_COUNTS
    ]
    auto_result = module.AutoMN64Result(
        case_id=case.case_id,
        success=True,
        selected_m=case.planted_term_count,
        selected_n=case.planted_term_count,
        recovered_nnz=case.planted_term_count,
        moment_residual=1e-12,
        polynomial_residual=1e-13,
        evaluated_grid_count=4,
        rank_lower_bound=case.planted_term_count,
        certified_optimal=True,
        runtime_seconds=0.1,
    )
    summary = module.summarize_results([case], records, stages, [auto_result])
    case_summary = summary["by_case"][case.case_id]
    assert summary["total_unique_starts_executed"] == 64
    assert case_summary["success_by_64"] is True
    assert case_summary["first_success_start_index"] == 9
    assert case_summary["nearest_start_index"] == 0
    assert len(case_summary["stages"]) == 4
    assert case_summary["formal_auto_mn_64"]["success"] is True
