"""Targeted tests for the general-Waring local-conditioning diagnostic."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

from ternary_waring.double_vandermonde_sparse.general_waring_cases import (
    generate_general_waring_pilot_cases,
)


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_general_waring_local_conditioning.py"
)


def _load_module():
    name = "diagnose_general_waring_local_conditioning_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_selects_exactly_the_six_reported_cases():
    module = _load_module()
    cases = module.select_failure_cases()
    assert len(cases) == 6
    assert [case.case_id for case in cases] == list(module.FAILURE_CASE_IDS)


def test_matching_support_is_diagonal_and_not_full_grid():
    module = _load_module()
    for case in module.select_failure_cases():
        support = module.planted_matching_support(case)
        assert support == tuple(
            (index, index) for index in range(case.planted_term_count)
        )
        if case.planted_term_count > 1:
            assert len(support) < case.planted_term_count**2


def test_projected_residual_refits_gamma_on_every_call(monkeypatch):
    module = _load_module()
    case = generate_general_waring_pilot_cases()[0]
    original = module.np.linalg.lstsq
    calls = []

    def counted_lstsq(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module.np.linalg, "lstsq", counted_lstsq)
    residual = module.make_projected_residual(case)
    theta = np.concatenate((case.beta_values, case.gamma_values))
    first = residual(theta)
    second = residual(theta)

    assert len(calls) == 2
    np.testing.assert_array_equal(first, second)
    assert calls[0][1]["rcond"] is None


def test_exact_and_perturbed_theta_reuse_frozen_direction_without_mutation():
    module = _load_module()
    case = module.select_failure_cases()[0]
    original_seed = case.case_seed
    original_poly = case.polynomial
    exact = np.concatenate((case.beta_values, case.gamma_values))

    old_b, old_c = module.perturbed_planted_nodes(
        case, module.PERTURBATION_SCALE
    )
    new_b, new_c = module.perturbed_planted_nodes(
        case, module.PERTURBATION_SCALE
    )
    np.testing.assert_array_equal(old_b, new_b)
    np.testing.assert_array_equal(old_c, new_c)
    assert case.case_seed == original_seed
    assert case.polynomial is original_poly
    np.testing.assert_array_equal(
        exact, np.concatenate((case.beta_values, case.gamma_values))
    )


def test_two_and_three_point_jacobians_have_expected_dimensions():
    module = _load_module()
    case = generate_general_waring_pilot_cases()[0]
    theta = np.concatenate((case.beta_values, case.gamma_values))
    residual = module.make_projected_residual(case)
    two, three = module.finite_difference_jacobians(residual, theta)
    moment_count = len(case.polynomial.normalized_vector())

    assert two.shape == (moment_count, 2 * case.planted_term_count)
    assert three.shape == two.shape
    assert np.all(np.isfinite(two))
    assert np.all(np.isfinite(three))


def test_svd_condition_fields_are_consistent():
    module = _load_module()
    matrix = np.asarray([[3.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    metrics = module.matrix_condition_metrics(matrix)

    assert metrics.shape == (3, 2)
    np.testing.assert_allclose(metrics.singular_values, (3.0, 1.0))
    assert metrics.sigma_max == 3.0
    assert metrics.sigma_min == 1.0
    assert metrics.condition_number == 3.0
    assert metrics.numerical_rank == 2
    assert metrics.rank_tolerance == 3 * np.finfo(float).eps * 3.0
    np.testing.assert_allclose(metrics.column_norms, (3.0, 1.0))


def test_single_case_diagnostic_records_jacobian_and_matching_matrix_metrics():
    module = _load_module()
    case = generate_general_waring_pilot_cases()[0]
    result = module.diagnose_theta(
        case, "exact", case.beta_values.copy(), case.gamma_values.copy()
    )
    moment_count = len(case.polynomial.normalized_vector())

    assert result.theta_state == "exact"
    assert result.matching_support == ((0, 0),)
    assert result.jacobian_2point_shape == (moment_count, 2)
    assert result.jacobian_3point_shape == (moment_count, 2)
    assert result.matching_matrix_shape == (moment_count, 1)
    assert len(result.jacobian_2point_column_norms) == 2
    assert len(result.jacobian_3point_column_norms) == 2
    assert result.projected_residual_norm < 1e-10
    assert np.isfinite(result.jacobian_relative_difference)


def test_diagnosis_does_not_modify_polynomial_or_case_seed():
    module = _load_module()
    case = generate_general_waring_pilot_cases()[0]
    original_seed = case.case_seed
    original_vector = np.asarray(case.polynomial.normalized_vector()).copy()

    module.diagnose_theta(
        case, "exact", case.beta_values.copy(), case.gamma_values.copy()
    )

    assert case.case_seed == original_seed
    np.testing.assert_array_equal(
        case.polynomial.normalized_vector(), original_vector
    )
