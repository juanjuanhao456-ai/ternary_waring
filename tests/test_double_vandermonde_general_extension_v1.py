"""Frozen manifest checks for mixed5000-v1 G2 and its pilot40."""

from collections import Counter
import hashlib

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_general_extension_v1_cases,
    select_double_vandermonde_general_extension_v1_pilot_cases,
)


@pytest.fixture(scope="module")
def g2_cases():
    return generate_double_vandermonde_general_extension_v1_cases()


def test_g2_formal_manifest_has_frozen_counts(g2_cases) -> None:
    assert len(g2_cases) == 700
    assert Counter(case.profile_id for case in g2_cases) == {
        "G2a": 200,
        "G2b": 50,
        "G2c": 150,
        "G2d": 150,
        "G2e": 100,
        "G2f": 50,
    }
    assert Counter(case.degree for case in g2_cases) == {
        5: 20,
        6: 60,
        8: 140,
        10: 60,
        12: 140,
        15: 140,
        20: 80,
        24: 60,
    }
    assert Counter(case.planted_term_count for case in g2_cases) == {
        2: 100,
        3: 175,
        4: 175,
        5: 100,
        6: 50,
        7: 50,
        8: 50,
    }
    assert len({case.case_id for case in g2_cases}) == 700
    assert len({case.case_seed for case in g2_cases}) == 700


def test_g2_profile_metadata_and_search_policies_are_frozen(g2_cases) -> None:
    expected = {
        "G2a": (
            401,
            "high_rank_capacity_limited",
            "expensive",
            "in_model_search_limited",
            True,
            "search_limited",
            "cap_4x4",
        ),
        "G2b": (
            402,
            "hard_rank4",
            "expensive",
            "general_representable",
            True,
            "in_model",
            "fixed_4x4",
        ),
        "G2c": (
            403,
            "near_degenerate_forms",
            "extreme",
            "general_representable_numerical_stress",
            True,
            "in_model",
            "fixed_rxr",
        ),
        "G2d": (
            404,
            "near_zero_x_coefficient",
            "extreme",
            "x_chart_numerical_stress",
            True,
            "in_model",
            "fixed_rxr",
        ),
        "G2e": (
            405,
            "single_x_chart_out_of_model",
            "cheap",
            "single_x_chart_out_of_model",
            False,
            "out_of_model_record_only",
            "record_only",
        ),
        "G2f": (
            406,
            "searchable_rank5",
            "extreme",
            "general_representable_extreme",
            True,
            "in_model",
            "fixed_5x5",
        ),
    }
    for case in g2_cases:
        assert (
            case.profile_code,
            case.difficulty_class,
            case.cost_class,
            case.model_class,
            case.solver_evaluable,
            case.evaluation_denominator_class,
            case.search_policy,
        ) == expected[case.profile_id]
        assert case.solver_should_run is case.solver_evaluable
        assert case.model_label == case.model_class

    expected_bounds = {
        "G2a": (4, 4),
        "G2b": (4, 4),
        "G2c": None,
        "G2d": None,
        "G2e": (None, None),
        "G2f": (5, 5),
    }
    for case in g2_cases:
        bounds = (case.search_max_m, case.search_max_n)
        if case.profile_id in {"G2c", "G2d"}:
            assert bounds == (
                case.planted_term_count,
                case.planted_term_count,
            )
        else:
            assert bounds == expected_bounds[case.profile_id]


def test_g2_case_ids_use_the_frozen_templates(g2_cases) -> None:
    first_by_profile = {}
    for case in g2_cases:
        first_by_profile.setdefault(case.profile_id, case.case_id)
    assert first_by_profile == {
        "G2a": (
            "dv5000_v1_G2_high_rank_capacity_limited_"
            "d06_r05_cap04x04_i0000"
        ),
        "G2b": "dv5000_v1_G2_hard_rank4_d06_r04_grid04x04_i0000",
        "G2c": (
            "dv5000_v1_G2_near_degenerate_forms_"
            "d08_r03_grid03x03_i0000"
        ),
        "G2d": (
            "dv5000_v1_G2_near_zero_x_coefficient_"
            "d08_r02_grid02x02_i0000"
        ),
        "G2e": (
            "dv5000_v1_G2_single_x_chart_out_of_model_"
            "d05_r02_record_only_i0000"
        ),
        "G2f": "dv5000_v1_G2_searchable_rank5_d06_r05_grid05x05_i0000",
    }


def test_g2_case_seeds_and_parameters_are_traversal_independent(g2_cases) -> None:
    specs = benchmark_module._general_extension_v1_specs()
    chosen = (
        specs[0],
        specs[199],
        specs[200],
        specs[399],
        specs[549],
        specs[550],
        specs[-1],
    )
    regenerated = {
        case.case_id: case
        for case in (
            benchmark_module._generate_general_extension_v1_case(2050, spec)
            for spec in reversed(chosen)
        )
    }
    original = {case.case_id: case for case in g2_cases}
    for case_id, actual in regenerated.items():
        expected = original[case_id]
        assert actual.case_seed == expected.case_seed
        np.testing.assert_array_equal(actual.a_values, expected.a_values)
        np.testing.assert_array_equal(actual.b_values, expected.b_values)
        np.testing.assert_array_equal(actual.c_values, expected.c_values)
        np.testing.assert_array_equal(actual.lambda_values, expected.lambda_values)
        np.testing.assert_array_equal(actual.beta_values, expected.beta_values)
        np.testing.assert_array_equal(actual.gamma_values, expected.gamma_values)

    first = chosen[0]
    expected_seed = int(
        np.random.SeedSequence(
            (2050, 5000, 1, 4, 401, first.degree, first.planted_term_count, 0)
        ).generate_state(1, dtype=np.uint64)[0]
    )
    assert original[benchmark_module._general_extension_v1_case_id(first)].case_seed == (
        expected_seed
    )


def test_g2_manifest_is_in_canonical_order(g2_cases) -> None:
    profile_index = {
        profile: index
        for index, profile in enumerate(
            benchmark_module._GENERAL_EXTENSION_V1_PROFILE_ORDER
        )
    }
    keys = [
        (
            profile_index[case.profile_id],
            case.degree,
            case.planted_term_count,
            case.replicate,
        )
        for case in g2_cases
    ]
    assert keys == sorted(keys)


def test_g2b_ratio_mapping_and_close_pair_are_frozen(g2_cases) -> None:
    cases = [case for case in g2_cases if case.profile_id == "G2b"]
    for case in cases:
        expected_ratio = (10.0, 30.0, 100.0)[case.replicate % 3]
        actual_ratio = np.max(np.abs(case.lambda_values)) / np.min(
            np.abs(case.lambda_values)
        )
        assert case.weight_imbalance_ratio == expected_ratio
        assert actual_ratio == pytest.approx(expected_ratio)
        assert 0.01 <= case.close_pair_affine_separation <= 0.08
        assert case.planted_term_count == 4


def test_g2a_reuses_g1_normal_affine_distinctness(g2_cases) -> None:
    cases = [case for case in g2_cases if case.profile_id == "G2a"]
    for case in cases:
        assert case.planted_term_count > case.search_max_m
        assert case.planted_term_count > case.search_max_n
        assert not case.search_envelope_contains_planted_representation
        assert np.all(np.abs(case.a_values) >= 0.25)
        assert np.all((np.abs(case.lambda_values) >= 0.5))
        assert np.all((np.abs(case.lambda_values) <= 3.0))
        for values in (case.beta_values, case.gamma_values):
            assert min(
                abs(values[left] - values[right])
                for left in range(len(values))
                for right in range(left + 1, len(values))
            ) >= 1e-4


def test_g2c_has_the_frozen_nonrepeated_close_pair(g2_cases) -> None:
    cases = [case for case in g2_cases if case.profile_id == "G2c"]
    for case in cases:
        assert 1e-3 <= case.close_pair_affine_separation <= 1e-2
        assert np.all(np.abs(case.a_values) >= 0.25)
        assert np.all(np.abs(case.lambda_values) >= 0.5)
        assert np.all(np.abs(case.lambda_values) <= 3.0)
        for values in (case.beta_values, case.gamma_values):
            assert min(
                abs(values[left] - values[right])
                for left in range(len(values))
                for right in range(left + 1, len(values))
            ) >= 1e-4
        for left in range(case.planted_term_count):
            for right in range(left + 1, case.planted_term_count):
                assert benchmark_module._general_waring_large_v1._projective_distance(
                    np.asarray(
                        (
                            case.a_values[left],
                            case.b_values[left],
                            case.c_values[left],
                        )
                    ),
                    np.asarray(
                        (
                            case.a_values[right],
                            case.b_values[right],
                            case.c_values[right],
                        )
                    ),
                ) > 0.0


def test_g2d_x_coefficients_are_nonzero_and_in_range(g2_cases) -> None:
    cases = [case for case in g2_cases if case.profile_id == "G2d"]
    assert cases
    for case in cases:
        absolute_a = np.abs(case.a_values)
        assert np.all(absolute_a != 0.0)
        assert np.all(absolute_a >= 1e-4)
        assert np.all(absolute_a <= 1e-2)
        np.testing.assert_allclose(
            case.b_values**2 + case.c_values**2,
            1.0 - case.a_values**2,
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.all(np.abs(case.lambda_values) >= 0.5)
        assert np.all(np.abs(case.lambda_values) <= 3.0)
        assert case.chart_compatible


def test_g2e_has_exactly_one_frozen_zero_term_and_is_record_only(g2_cases) -> None:
    cases = [case for case in g2_cases if case.profile_id == "G2e"]
    assert cases
    for case in cases:
        zero_indices = np.flatnonzero(case.a_values == 0.0).tolist()
        expected_index = case.replicate % case.planted_term_count
        assert zero_indices == [expected_index]
        assert case.zero_term_index == expected_index
        assert not case.solver_evaluable
        assert not case.solver_should_run
        assert case.search_policy == "record_only"
        assert case.search_max_m is None
        assert case.search_max_n is None
        assert case.evaluation_denominator_class == "out_of_model_record_only"
        assert case.exact_planted_decomposition


def test_g2f_is_searchable_rank5_with_matching_grid_metadata(g2_cases) -> None:
    cases = [case for case in g2_cases if case.profile_id == "G2f"]
    assert len(cases) == 50
    for case in cases:
        assert case.planted_term_count == 5
        assert (case.search_max_m, case.search_max_n) == (5, 5)
        assert case.search_envelope_contains_planted_representation
        assert len(np.unique(case.beta_values)) == 5
        assert len(np.unique(case.gamma_values)) == 5


def _reference_pilot_ids(g2_cases) -> set[str]:
    selected = set()
    for profile_id, degree, planted_term_count in (
        benchmark_module._GENERAL_EXTENSION_V1_PILOT_CELLS
    ):
        eligible = [
            case
            for case in g2_cases
            if (
                case.profile_id,
                case.degree,
                case.planted_term_count,
            )
            == (profile_id, degree, planted_term_count)
        ]
        if profile_id == "G2b":
            remainder = benchmark_module._GENERAL_EXTENSION_V1_G2B_PILOT_REMAINDERS[
                (degree, planted_term_count)
            ]
            eligible = [
                case for case in eligible if case.replicate % 3 == remainder
            ]
        elif profile_id == "G2e":
            zero_index = (
                benchmark_module._GENERAL_EXTENSION_V1_G2E_PILOT_ZERO_INDICES[
                    (degree, planted_term_count)
                ]
            )
            eligible = [
                case
                for case in eligible
                if case.replicate % planted_term_count == zero_index
            ]
        selected.add(
            min(
                eligible,
                key=lambda case: (
                    hashlib.sha256(
                        (
                            case.case_id
                            + "mixed5000_v1_G2_pilot40_seed2050"
                        ).encode("utf-8")
                    ).digest(),
                    case.case_id,
                ),
            ).case_id
        )
    return selected


def test_g2_pilot40_is_exact_subset_with_frozen_coverage(g2_cases) -> None:
    pilot = select_double_vandermonde_general_extension_v1_pilot_cases(g2_cases)
    assert len(pilot) == 40
    assert len({case.case_id for case in pilot}) == 40
    assert {case.case_id for case in pilot} <= {
        case.case_id for case in g2_cases
    }
    assert {case.case_id for case in pilot} == _reference_pilot_ids(g2_cases)
    assert Counter(case.profile_id for case in pilot) == {
        "G2a": 10,
        "G2b": 3,
        "G2c": 8,
        "G2d": 8,
        "G2e": 6,
        "G2f": 5,
    }
    assert sum(case.degree == 20 for case in pilot) == 6
    assert sum(case.degree == 24 for case in pilot) == 5
    assert {
        case.weight_imbalance_ratio
        for case in pilot
        if case.profile_id == "G2b"
    } == {10.0, 30.0, 100.0}
    assert all(
        case.zero_term_index
        == benchmark_module._GENERAL_EXTENSION_V1_G2E_PILOT_ZERO_INDICES[
            (case.degree, case.planted_term_count)
        ]
        for case in pilot
        if case.profile_id == "G2e"
    )
    g2f = [case for case in pilot if case.profile_id == "G2f"]
    assert len(g2f) == 5
    assert all(
        case.solver_evaluable
        and (case.search_max_m, case.search_max_n) == (5, 5)
        for case in g2f
    )


def test_g2_pilot_selection_is_input_order_independent(g2_cases) -> None:
    forward = select_double_vandermonde_general_extension_v1_pilot_cases(g2_cases)
    reverse = select_double_vandermonde_general_extension_v1_pilot_cases(
        reversed(g2_cases)
    )
    assert [case.case_id for case in reverse] == [
        case.case_id for case in forward
    ]
