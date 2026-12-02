"""Targeted checks for the 30-case general ternary Waring pilot."""

from collections import Counter
from dataclasses import fields

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.general_waring_cases as module
from ternary_waring.double_vandermonde_sparse.general_waring_cases import (
    GeneralWaringCase,
    generate_general_waring_pilot_cases,
    validate_general_waring_pilot_manifest,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)
from ternary_waring.synthetic import generate_waring_polynomial
from ternary_waring.weights import decomposition_residual, reconstruct_from_affine_points


@pytest.fixture(scope="module")
def pilot_cases() -> list[GeneralWaringCase]:
    return generate_general_waring_pilot_cases()


def test_general_waring_pilot_has_exact_manifest(pilot_cases) -> None:
    assert len(pilot_cases) == 30
    assert len({case.case_id for case in pilot_cases}) == 30
    assert len({case.case_seed for case in pilot_cases}) == 30
    assert Counter(case.degree for case in pilot_cases) == {
        3: 6,
        5: 6,
        8: 6,
        12: 6,
        15: 6,
    }
    assert Counter(case.planted_term_count for case in pilot_cases) == {
        1: 5,
        2: 10,
        3: 10,
        4: 5,
    }
    assert Counter(case.difficulty_class for case in pilot_cases) == {
        "normal": 16,
        "closer_linear_forms": 7,
        "weight_imbalance": 7,
    }
    assert "true_rank" not in {field.name for field in fields(GeneralWaringCase)}


def test_general_waring_pilot_is_deterministic_and_order_independent(
    pilot_cases,
) -> None:
    regenerated = generate_general_waring_pilot_cases(global_seed=2060)
    assert [case.case_id for case in regenerated] == [case.case_id for case in pilot_cases]
    for expected, actual in zip(pilot_cases, regenerated):
        assert actual.case_seed == expected.case_seed
        np.testing.assert_array_equal(actual.a_values, expected.a_values)
        np.testing.assert_array_equal(actual.b_values, expected.b_values)
        np.testing.assert_array_equal(actual.c_values, expected.c_values)
        np.testing.assert_array_equal(actual.lambda_values, expected.lambda_values)

    specs = module._general_waring_specs()
    subset = (specs[0], specs[8], specs[17], specs[29])
    reversed_cases = {
        case.case_id: case
        for case in (
            module._generate_general_waring_case(2060, spec)
            for spec in reversed(subset)
        )
    }
    for spec in subset:
        expected = module._generate_general_waring_case(2060, spec)
        actual = reversed_cases[expected.case_id]
        assert actual.case_seed == expected.case_seed
        np.testing.assert_array_equal(actual.a_values, expected.a_values)


def test_general_waring_chart_normalization_and_search_envelope(pilot_cases) -> None:
    for case in pilot_cases:
        assert case.chart_compatible is True
        assert np.all(np.abs(case.a_values) >= 0.25)
        np.testing.assert_allclose(case.beta_values, case.b_values / case.a_values)
        np.testing.assert_allclose(case.gamma_values, case.c_values / case.a_values)
        np.testing.assert_allclose(
            case.affine_weight_values,
            case.lambda_values * case.a_values**case.degree,
        )
        assert (case.search_max_m, case.search_max_n) == (
            case.planted_term_count,
            case.planted_term_count,
        )


def test_general_polynomial_and_matching_gamma_reconstruct(pilot_cases) -> None:
    for case in pilot_cases:
        factors = np.column_stack((case.a_values, case.b_values, case.c_values))
        direct = generate_waring_polynomial(case.degree, case.lambda_values, factors)
        np.testing.assert_allclose(
            direct.normalized_vector(), case.polynomial.normalized_vector(), rtol=1e-11, atol=1e-11
        )

        gamma_matrix = np.diag(case.affine_weight_values)
        matching_moments, matching_indices = moments_from_parameters(
            case.degree, case.beta_values, case.gamma_values, gamma_matrix
        )
        polynomial_moments, polynomial_indices = polynomial_to_moment_vector(case.polynomial)
        assert matching_indices == polynomial_indices
        np.testing.assert_allclose(
            matching_moments, polynomial_moments, rtol=1e-10, atol=1e-10
        )

        reconstructed = reconstruct_from_affine_points(
            case.degree,
            list(zip(case.beta_values, case.gamma_values)),
            list(case.affine_weight_values),
        )
        assert decomposition_residual(case.polynomial, reconstructed) < 1e-10


def test_general_cases_do_not_accidentally_share_affine_nodes(pilot_cases) -> None:
    for case in pilot_cases:
        if case.planted_term_count < 2:
            continue
        beta_distances = np.abs(case.beta_values[:, None] - case.beta_values[None, :])
        gamma_distances = np.abs(case.gamma_values[:, None] - case.gamma_values[None, :])
        upper = np.triu_indices(case.planted_term_count, k=1)
        assert np.all(beta_distances[upper] >= module._MIN_AFFINE_COORDINATE_SEPARATION)
        assert np.all(gamma_distances[upper] >= module._MIN_AFFINE_COORDINATE_SEPARATION)


def test_difficulty_rules_are_numerically_bounded(pilot_cases) -> None:
    for case in pilot_cases:
        factors = np.column_stack((case.a_values, case.b_values, case.c_values))
        if case.difficulty_class == "closer_linear_forms":
            pairwise = [
                module._projective_distance(factors[i], factors[j])
                for i in range(case.planted_term_count)
                for j in range(i + 1, case.planted_term_count)
            ]
            close = [
                value
                for value in pairwise
                if module._CLOSE_PROJECTIVE_SEPARATION[0]
                <= value
                <= module._CLOSE_PROJECTIVE_SEPARATION[1]
            ]
            assert len(close) == 1
        elif case.difficulty_class == "weight_imbalance":
            magnitudes = np.abs(case.lambda_values)
            ratio = float(np.max(magnitudes) / np.min(magnitudes))
            assert 10.0 <= ratio <= 50.0
        else:
            assert np.all(np.abs(case.lambda_values) >= 0.5)
            assert np.all(np.abs(case.lambda_values) <= 3.0)


def test_manifest_validation_rejects_wrong_identity(pilot_cases) -> None:
    validate_general_waring_pilot_manifest(pilot_cases)
    with pytest.raises(ValueError, match="30 cases"):
        validate_general_waring_pilot_manifest(pilot_cases[:-1])
