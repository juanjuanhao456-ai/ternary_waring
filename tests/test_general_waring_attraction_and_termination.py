"""Targeted tests for attraction-basin and termination diagnostics."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_general_waring_attraction_and_termination.py"
)


def _load_module():
    name = "diagnose_general_waring_attraction_and_termination_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _record(module, case, scale, success=True, **overrides):
    values = dict(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        perturbation_scale=scale,
        initialization_type="planted_exact" if scale == 0 else "planted_perturbed",
        n_starts=1,
        case_seed=case.case_seed,
        initial_theta_error=scale,
        initial_moment_residual=1e-10,
        initial_polynomial_residual=2e-9,
        initial_residual_amplification=20.0,
        initial_matching_matrix_condition_number=2.0,
        final_success=success,
        final_moment_residual=1e-12 if success else 1e-5,
        final_polynomial_residual=2e-11 if success else 2e-4,
        final_residual_amplification=20.0,
        final_node_error=1e-12 if success else 1e-2,
        final_weight_error=1e-12 if success else 1e-2,
        scipy_success=True,
        status=2,
        message="`ftol` termination condition is satisfied.",
        termination_category="ftol",
        nfev=4,
        njev=4,
        cost=1e-20,
        optimality=1e-12,
        active_mask=(0,) * (2 * case.planted_term_count),
        runtime_seconds=0.01,
    )
    values.update(overrides)
    return module.AttractionTerminationResult(**values)


def test_selects_exactly_six_frozen_failure_cases():
    module = _load_module()
    cases = module.select_failure_cases()
    assert len(cases) == 6
    assert [case.case_id for case in cases] == list(module.FAILURE_CASE_IDS)


def test_planted_support_and_sweep_are_exact():
    module = _load_module()
    assert module.PERTURBATION_SCALES == (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
    for case in module.select_failure_cases():
        assert module.planted_matching_support(case) == tuple(
            (index, index) for index in range(case.planted_term_count)
        )


def test_exact_and_perturbed_nodes_reuse_prior_deterministic_direction():
    module = _load_module()
    case = module.select_failure_cases()[0]
    original_polynomial = case.polynomial
    original_seed = case.case_seed
    exact_b, exact_c = module.initial_nodes(case, 0.0)
    np.testing.assert_array_equal(exact_b, case.beta_values)
    np.testing.assert_array_equal(exact_c, case.gamma_values)

    for scale in module.PERTURBATION_SCALES[1:]:
        expected_b, expected_c = module.perturbed_planted_nodes(case, scale)
        actual_b, actual_c = module.initial_nodes(case, scale)
        np.testing.assert_array_equal(actual_b, expected_b)
        np.testing.assert_array_equal(actual_c, expected_c)
    assert case.polynomial is original_polynomial
    assert case.case_seed == original_seed


def test_matching_fit_refits_gamma_each_time(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[1]
    original = module.np.linalg.lstsq
    calls = []

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module.np.linalg, "lstsq", counted)
    module._matching_fit(case, case.beta_values, case.gamma_values)
    module._matching_fit(case, case.beta_values, case.gamma_values)
    assert len(calls) == 2
    assert all(call[1]["rcond"] is None for call in calls)


def test_capture_wrapper_preserves_call_and_restores_function(monkeypatch):
    module = _load_module()
    sentinel = object()
    calls = []

    def fake_least_squares(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(module.variable_projection_module, "least_squares", fake_least_squares)
    with module.capture_least_squares_result() as captured:
        returned = module.variable_projection_module.least_squares("fun", "x0", jac="2-point")
    assert returned is sentinel
    assert captured == [sentinel]
    assert calls == [(('fun', 'x0'), {'jac': '2-point'})]
    assert module.variable_projection_module.least_squares is fake_least_squares


def test_termination_status_mapping_is_explicit():
    module = _load_module()
    assert module.termination_category(0) == "max_nfev"
    assert module.termination_category(1) == "gtol"
    assert module.termination_category(2) == "ftol"
    assert module.termination_category(3) == "xtol"
    assert module.termination_category(4) == "ftol_and_xtol"
    assert module.termination_category(-1) == "other"


def test_run_theta_records_raw_scipy_fields_without_changing_solver(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[1]
    theta_size = 2 * case.planted_term_count
    optimization = SimpleNamespace(
        success=True,
        status=3,
        message="`xtol` termination condition is satisfied.",
        nfev=7,
        njev=5,
        cost=2.5e-20,
        optimality=3e-12,
        active_mask=np.zeros(theta_size, dtype=int),
    )
    gamma = np.diag(case.affine_weight_values)
    fake_result = SimpleNamespace(
        b=case.beta_values.copy(),
        c=case.gamma_values.copy(),
        Gamma=gamma,
        final_residual_norm=1e-14,
    )

    def fake_update(degree, initial_b, initial_c, support, moments):
        assert degree == case.degree
        assert support == module.planted_matching_support(case)
        assert len(moments) == len(case.polynomial.normalized_vector())
        module.variable_projection_module.least_squares(lambda x: x, np.zeros(1))
        return fake_result

    monkeypatch.setattr(
        module.variable_projection_module, "least_squares", lambda *a, **k: optimization
    )
    monkeypatch.setattr(
        module.variable_projection_module, "update_bc_variable_projection", fake_update
    )
    record = module.run_theta_diagnostic(case, 0.0)
    assert record.final_success is True
    assert record.status == 3
    assert record.termination_category == "xtol"
    assert record.nfev == 7
    assert record.njev == 5
    assert record.cost == 2.5e-20
    assert record.optimality == 3e-12
    assert record.active_mask == (0,) * theta_size
    assert record.initial_theta_error == 0.0


def test_summary_reports_largest_successful_radius_and_multiple_labels():
    module = _load_module()
    case = module.select_failure_cases()[1]
    records = [
        _record(module, case, 0.0, True),
        _record(module, case, 1e-4, True),
        _record(module, case, 1e-3, True),
        _record(module, case, 1e-2, False),
        _record(module, case, 1e-1, False),
    ]
    flags = module.classify_case_results(records)
    assert flags["largest_successful_perturbation_scale"] == 1e-3
    assert flags["global_initialization_sensitive"] is True
    assert flags["narrow_local_basin"] is True
    assert flags["high_degree_residual_amplification"] is True
    assert flags["optimizer_stopping_sensitive"] is True

    summary = module.summarize_results([case], records)
    assert summary["case_count"] == 1
    assert summary["result_count"] == 5
    assert summary["by_perturbation_scale"]["1e-02"]["success_count"] == 0
    assert len(summary["d12_r1"]) == 5
