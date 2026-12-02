"""Targeted tests for the independent gtol-sensitivity diagnostic."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_general_waring_gtol_sensitivity.py"
)


def _load_module():
    name = "diagnose_general_waring_gtol_sensitivity_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _record(module, case, scale, gtol, success, moment, polynomial):
    return module.GtolSensitivityResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        case_seed=case.case_seed,
        perturbation_scale=scale,
        gtol=gtol,
        initial_moment_residual=1e-4,
        final_success=success,
        final_moment_residual=moment,
        final_polynomial_residual=polynomial,
        final_node_error=1e-3,
        final_weight_error=1e-3,
        status=1,
        message="`gtol` termination condition is satisfied.",
        termination_category="gtol",
        nfev=3,
        njev=3,
        cost=moment**2 / 2,
        optimality=gtol / 2,
        runtime_seconds=0.01,
        polynomial_to_moment_residual_ratio=polynomial / moment,
    )


def test_strict_six_cases_and_three_gtols():
    module = _load_module()
    cases = module.select_failure_cases()
    assert len(cases) == 6
    assert [case.case_id for case in cases] == list(module.FAILURE_CASE_IDS)
    assert module.GTOL_VALUES == (1e-8, 1e-10, 1e-12)


def test_experiment_matrix_is_four_by_three_without_duplicates():
    module = _load_module()
    matrix = module.experiment_matrix()
    assert len(matrix) == 12
    assert len(set(matrix)) == 12
    assert {scale for scale, _ in matrix} == {0.0, 1e-4, 1e-3, 1e-2}
    assert {gtol for _, gtol in matrix} == {1e-8, 1e-10, 1e-12}


def test_only_gtol_changes_in_least_squares_options():
    module = _load_module()
    options = [module.least_squares_options(gtol) for gtol in module.GTOL_VALUES]
    expected_fixed = {
        "method": "trf",
        "jac": "2-point",
        "ftol": 1e-8,
        "xtol": 1e-8,
        "max_nfev": None,
    }
    for gtol, option in zip(module.GTOL_VALUES, options):
        assert option["gtol"] == gtol
        assert {key: value for key, value in option.items() if key != "gtol"} == expected_fixed
        assert "x_scale" not in option
        assert "diff_step" not in option


def test_all_gtols_at_a_scale_receive_identical_initial_theta(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[0]
    calls = []

    def fake_run(active_case, scale, gtol, *, initial_b, initial_c):
        calls.append((scale, gtol, initial_b.copy(), initial_c.copy()))
        return _record(module, active_case, scale, gtol, True, 1e-12, 2e-12)

    monkeypatch.setattr(module, "run_gtol_diagnostic", fake_run)
    records = module.run_case_diagnostic(case)
    assert len(records) == 12
    for scale in module.PERTURBATION_SCALES:
        selected = [call for call in calls if call[0] == scale]
        assert len(selected) == 3
        for _, _, b, c in selected[1:]:
            np.testing.assert_array_equal(b, selected[0][2])
            np.testing.assert_array_equal(c, selected[0][3])


def test_optimizer_residual_refits_gamma_on_every_evaluation(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[1]
    calls = []
    original = module._matching_fit

    def counted(active_case, b, c):
        calls.append((active_case, b.copy(), c.copy()))
        return original(active_case, b, c)

    monkeypatch.setattr(module, "_matching_fit", counted)
    residual = module.make_optimizer_residual(case)
    theta = np.concatenate((case.beta_values, case.gamma_values))
    first = residual(theta)
    second = residual(theta)
    assert len(calls) == 2
    np.testing.assert_array_equal(first, second)


def test_raw_termination_fields_and_controlled_options_are_recorded(monkeypatch):
    module = _load_module()
    case = module.select_failure_cases()[1]
    captured = {}
    theta = np.concatenate((case.beta_values, case.gamma_values))

    def fake_least_squares(fun, theta0, **kwargs):
        captured["theta0"] = theta0.copy()
        captured["kwargs"] = kwargs.copy()
        fun(theta0)
        return SimpleNamespace(
            x=theta0.copy(),
            success=True,
            status=1,
            message="`gtol` termination condition is satisfied.",
            nfev=2,
            njev=1,
            cost=1e-24,
            optimality=5e-11,
        )

    monkeypatch.setattr(module, "least_squares", fake_least_squares)
    result = module.run_gtol_diagnostic(case, 0.0, 1e-10)
    np.testing.assert_array_equal(captured["theta0"], theta)
    assert captured["kwargs"] == module.least_squares_options(1e-10)
    assert result.status == 1
    assert result.termination_category == "gtol"
    assert result.nfev == 2
    assert result.njev == 1
    assert result.cost == 1e-24
    assert result.optimality == 5e-11


def test_summary_classifies_rescue_improvement_and_no_improvement():
    module = _load_module()
    cases = module.select_failure_cases()[:3]
    all_records = []
    for case_index, case in enumerate(cases):
        for scale in module.PERTURBATION_SCALES:
            baseline_success = scale == 0.0
            baseline = _record(
                module, case, scale, 1e-8, baseline_success, 1e-6, 1e-5
            )
            if case_index == 0 and scale == 1e-3:
                ten = _record(module, case, scale, 1e-10, True, 1e-10, 1e-9)
                twelve = _record(module, case, scale, 1e-12, True, 1e-11, 1e-10)
            elif case_index == 1 and scale == 1e-2:
                ten = _record(module, case, scale, 1e-10, False, 5e-7, 5e-6)
                twelve = _record(module, case, scale, 1e-12, False, 4e-7, 4e-6)
            else:
                ten = _record(
                    module, case, scale, 1e-10, baseline_success, 1e-6, 1e-5
                )
                twelve = _record(
                    module, case, scale, 1e-12, baseline_success, 1e-6, 1e-5
                )
            all_records.extend((baseline, ten, twelve))

    summary = module.summarize_results(cases, all_records)
    first = summary["classifications"][cases[0].case_id]
    second = summary["classifications"][cases[1].case_id]
    third = summary["classifications"][cases[2].case_id]
    assert first["gtol_1e10_rescued"] is True
    assert first["gtol_1e12_rescued"] is True
    assert second["residual_improved_without_success"] is True
    assert third["no_material_improvement"] is True
    assert summary["result_count"] == 36
