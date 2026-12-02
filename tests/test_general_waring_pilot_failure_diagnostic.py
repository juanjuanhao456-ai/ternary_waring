"""Fast tests for the general-Waring pilot failure diagnostic."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_general_waring_pilot_failures.py"
)


def _load_module():
    name = "diagnose_general_waring_pilot_failures_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _diagnostic_result(module, case, test_name, success):
    return module.DiagnosticResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        test_name=test_name,
        success=success,
        selected_m=case.planted_term_count,
        selected_n=case.planted_term_count,
        recovered_nnz=case.planted_term_count,
        rank_lower_bound=case.planted_term_count,
        moment_residual=1e-12 if success else 1e-4,
        polynomial_residual=2e-13 if success else 2e-4,
        runtime_seconds=0.1,
        initialization_type="mock",
        n_starts=8,
        initial_b_error_to_planted=None,
        initial_c_error_to_planted=None,
        recovered_node_error=None,
        recovered_weight_error=None,
        requested_n_starts=8,
        executed_n_starts=8,
        early_stopped=False,
        early_stop_stage=None,
        early_stop_reason=None,
        failure_reason=None if success else "failed",
    )


def test_selects_exactly_the_six_reported_manifest_cases():
    module = _load_module()
    cases = module.select_failure_cases()

    assert len(cases) == 6
    assert [case.case_id for case in cases] == list(module.FAILURE_CASE_IDS)
    assert [(case.degree, case.planted_term_count) for case in cases] == [
        (8, 3),
        (12, 1),
        (12, 3),
        (12, 4),
        (15, 3),
        (15, 3),
    ]


def test_a_b_c_d_specs_are_exact():
    module = _load_module()
    assert module.required_test_specs() == (
        module.DiagnosticTestSpec("A_control_auto_8", "auto_mn", 8, "auto_init"),
        module.DiagnosticTestSpec(
            "B_more_starts_auto_32", "auto_mn", 32, "auto_init"
        ),
        module.DiagnosticTestSpec(
            "C_planted_fixed_grid", "fixed_grid", 1, "planted_exact"
        ),
    )
    assert module.perturbed_test_spec() == module.DiagnosticTestSpec(
        "D_perturbed_planted_1e-2",
        "fixed_grid",
        1,
        "planted_perturbed",
        1e-2,
    )


def test_32_start_initializations_have_the_same_first_eight():
    module = _load_module()
    for case in module.select_failure_cases():
        module.assert_initialization_prefix_consistency(case)


def test_planted_fixed_grid_uses_exact_beta_gamma_and_same_case(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[0]
    captured = {}

    def fake_fixed(poly, initial_b, initial_c, **kwargs):
        captured.update(
            poly=poly,
            initial_b=np.asarray(initial_b).copy(),
            initial_c=np.asarray(initial_c).copy(),
            kwargs=kwargs,
        )
        return SimpleNamespace(
            success=True,
            b=case.beta_values.copy(),
            c=case.gamma_values.copy(),
            Gamma=np.diag(case.affine_weight_values),
            nnz=case.planted_term_count,
            residual_norm=1e-14,
            polynomial_residual=2e-15,
            requested_n_starts=1,
            executed_n_starts=1,
            early_stopped=False,
            early_stop_stage=None,
            early_stop_reason=None,
            message="mock success",
        )

    monkeypatch.setattr(module, "solve_double_vandermonde_polynomial", fake_fixed)
    spec = module.required_test_specs()[2]
    result = module.run_diagnostic_test(
        case, spec, rank_lower_bound=case.planted_term_count
    )

    assert captured["poly"] is case.polynomial
    np.testing.assert_array_equal(captured["initial_b"], case.beta_values)
    np.testing.assert_array_equal(captured["initial_c"], case.gamma_values)
    assert captured["kwargs"] == {
        "residual_tol": 1e-8,
        "n_starts": 1,
        "seed": case.case_seed,
    }
    assert result.initial_b_error_to_planted == 0.0
    assert result.initial_c_error_to_planted == 0.0
    assert result.selected_m == case.planted_term_count
    assert result.selected_n == case.planted_term_count


def test_control_and_more_starts_use_exact_auto_mn_configuration(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[0]
    calls = []

    def fake_auto(poly, **kwargs):
        calls.append((poly, kwargs))
        return SimpleNamespace(
            success=False,
            selected_m=case.planted_term_count,
            selected_n=case.planted_term_count,
            b=case.beta_values.copy(),
            c=case.gamma_values.copy(),
            Gamma=np.diag(case.affine_weight_values),
            nnz=case.planted_term_count,
            residual_norm=1e-4,
            polynomial_residual=2e-4,
            requested_n_starts=kwargs["n_starts"],
            executed_n_starts=kwargs["n_starts"],
            early_stopped=False,
            early_stop_stage=None,
            early_stop_reason=None,
            message="mock failure",
        )

    monkeypatch.setattr(module, "solve_double_vandermonde_auto_mn", fake_auto)
    for spec in module.required_test_specs()[:2]:
        module.run_diagnostic_test(
            case, spec, rank_lower_bound=case.planted_term_count
        )

    assert [kwargs["n_starts"] for _, kwargs in calls] == [8, 32]
    for poly, kwargs in calls:
        assert poly is case.polynomial
        assert kwargs["max_m"] == case.planted_term_count
        assert kwargs["max_n"] == case.planted_term_count
        assert kwargs["seed"] == case.case_seed
        assert kwargs["init_scale"] == 1.0
        assert kwargs["residual_tol"] == 1e-8
        assert kwargs["rank_lower_bound"] == case.planted_term_count
        assert kwargs["catalecticant_guided_pruning"] is True
        assert kwargs["adaptive_multistart"] is True


def test_perturbation_is_deterministic_without_mutating_case():
    module = _load_module()
    case = module.select_failure_cases()[2]
    original_poly = case.polynomial
    original_seed = case.case_seed
    original_beta = case.beta_values.copy()
    original_gamma = case.gamma_values.copy()

    first_b, first_c = module.perturbed_planted_nodes(case)
    second_b, second_c = module.perturbed_planted_nodes(case)

    np.testing.assert_array_equal(first_b, second_b)
    np.testing.assert_array_equal(first_c, second_c)
    assert not np.array_equal(first_b, original_beta)
    assert not np.array_equal(first_c, original_gamma)
    assert case.polynomial is original_poly
    assert case.case_seed == original_seed
    np.testing.assert_array_equal(case.beta_values, original_beta)
    np.testing.assert_array_equal(case.gamma_values, original_gamma)


def test_d_runs_only_after_c_success(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[0]
    calls = []

    monkeypatch.setattr(module, "assert_initialization_prefix_consistency", lambda _: None)
    monkeypatch.setattr(
        module,
        "catalecticant_rank_lower_bound",
        lambda poly: (case.planted_term_count, {}),
    )

    def fake_run(active_case, spec, rank_lower_bound):
        calls.append(spec.test_name)
        success = spec.test_name == "C_planted_fixed_grid"
        return _diagnostic_result(module, active_case, spec.test_name, success)

    monkeypatch.setattr(module, "run_diagnostic_test", fake_run)
    results = module.run_case_diagnostic(case)
    assert calls == [
        "A_control_auto_8",
        "B_more_starts_auto_32",
        "C_planted_fixed_grid",
        "D_perturbed_planted_1e-2",
    ]
    assert len(results) == 4

    calls.clear()

    def fake_failed_c(active_case, spec, rank_lower_bound):
        calls.append(spec.test_name)
        return _diagnostic_result(module, active_case, spec.test_name, False)

    monkeypatch.setattr(module, "run_diagnostic_test", fake_failed_c)
    results = module.run_case_diagnostic(case)
    assert calls == [
        "A_control_auto_8",
        "B_more_starts_auto_32",
        "C_planted_fixed_grid",
    ]
    assert len(results) == 3


def test_summary_uses_independent_rescue_labels():
    module = _load_module()
    case = module.select_failure_cases()[0]
    results = [
        _diagnostic_result(module, case, "A_control_auto_8", False),
        _diagnostic_result(module, case, "B_more_starts_auto_32", True),
        _diagnostic_result(module, case, "C_planted_fixed_grid", True),
        _diagnostic_result(module, case, "D_perturbed_planted_1e-2", False),
    ]
    flags = module.classify_case_results(results)
    assert flags == {
        "more_starts_rescued": True,
        "planted_init_rescued": True,
        "perturbed_planted_rescued": False,
        "local_solver_still_failed": False,
    }

    summary = module.summarize_results([case], results)
    assert summary["classifications"][case.case_id] == flags
    assert summary["classification_counts"] == {
        "more_starts_rescued": 1,
        "planted_init_rescued": 1,
        "perturbed_planted_rescued": 0,
        "local_solver_still_failed": 0,
    }


def test_d12_r1_summary_reports_tolerance_amplification_evidence():
    module = _load_module()
    case = next(
        case
        for case in module.select_failure_cases()
        if case.case_id == module.D12_R1_CASE_ID
    )
    control = _diagnostic_result(module, case, "A_control_auto_8", False)
    control.moment_residual = 1.6245e-9
    control.polynomial_residual = 7.4376e-8
    planted = _diagnostic_result(
        module, case, "C_planted_fixed_grid", True
    )
    planted.moment_residual = 1e-14
    planted.polynomial_residual = 2e-15
    results = [
        control,
        _diagnostic_result(module, case, "B_more_starts_auto_32", False),
        planted,
    ]

    check = module.summarize_results([case], results)[
        "d12_r1_tolerance_amplification_check"
    ]
    assert check["planted_init_machine_precision"] is True
    assert check["consistent_with_tolerance_amplification"] is True
    assert check["control_polynomial_residual"] == 7.4376e-8
