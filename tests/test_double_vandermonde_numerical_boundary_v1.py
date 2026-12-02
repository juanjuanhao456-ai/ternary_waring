"""Frozen manifest checks for mixed5000-v1 G3 and its pilot20."""

from collections import Counter
import hashlib

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_numerical_boundary_v1_cases,
    generate_double_vandermonde_numerical_boundary_v1_pilot_cases,
    select_double_vandermonde_numerical_boundary_v1_pilot_cases,
)


@pytest.fixture(scope="module")
def g3_cases():
    return generate_double_vandermonde_numerical_boundary_v1_cases()


def _expected_weight_ratio(profile_id: str, replicate: int) -> float:
    if profile_id == "G3c":
        ratios = (1e4, 1e5, 1e6)
    else:
        ratios = (1e2, 1e3, 1e4)
    return ratios[replicate // 4 if replicate < 7 else 2]


def _expected_coordinate_scale(replicate: int) -> float:
    scales = (10.0, 30.0, 100.0)
    return scales[replicate // 4 if replicate < 7 else 2]


def _expected_noise_multiplier(replicate: int) -> float:
    if replicate <= 3:
        return 0.5
    if replicate <= 6:
        return 1.0
    return 2.0


def test_g3_formal_manifest_has_frozen_counts(g3_cases) -> None:
    assert len(g3_cases) == 300
    assert Counter(case.profile_id for case in g3_cases) == {
        "G3a": 50,
        "G3b": 50,
        "G3c": 50,
        "G3d": 50,
        "G3e": 50,
        "G3f": 50,
    }
    assert Counter(case.degree for case in g3_cases) == {
        8: 60,
        12: 60,
        15: 60,
        20: 60,
        24: 60,
    }
    assert Counter(case.planted_term_count for case in g3_cases) == {
        3: 150,
        4: 100,
        5: 50,
    }
    assert len({case.case_id for case in g3_cases}) == 300
    assert len({case.case_seed for case in g3_cases}) == 300


def test_g3_manifest_metadata_and_search_bounds_are_frozen(g3_cases) -> None:
    expected = {
        "G3a": (
            501,
            "extremely_close_rank3",
            3,
            "general_representable_extreme_close_rank3",
            "in_model",
            "extreme",
            3,
            3,
        ),
        "G3b": (
            502,
            "extremely_close_rank4",
            4,
            "general_representable_extreme_close_rank4",
            "in_model",
            "extreme",
            4,
            4,
        ),
        "G3c": (
            503,
            "large_weight_range",
            4,
            "general_representable_large_weight_range",
            "in_model",
            "expensive",
            4,
            4,
        ),
        "G3d": (
            504,
            "large_coordinate_scale",
            3,
            "general_representable_large_coordinate_scale",
            "in_model",
            "expensive",
            3,
            3,
        ),
        "G3e": (
            505,
            "mixed_high_rank_stress",
            5,
            "general_representable_mixed_high_rank_stress",
            "in_model",
            "extreme",
            5,
            5,
        ),
        "G3f": (
            506,
            "noisy_tolerance_boundary",
            3,
            "noisy_non_exact_tolerance_boundary",
            "noisy_non_exact_boundary",
            "expensive",
            3,
            3,
        ),
    }
    for case in g3_cases:
        assert (
            case.profile_code,
            case.difficulty_class,
            case.planted_term_count,
            case.model_class,
            case.evaluation_denominator_class,
            case.cost_class,
            case.search_max_m,
            case.search_max_n,
        ) == expected[case.profile_id]
        assert case.benchmark_layer == "G3"
        assert case.search_policy == "bounded_auto_mn"
        assert case.solver_evaluable
        assert case.solver_should_run
        assert case.model_label == case.model_class


def test_g3_case_seeds_and_parameters_are_traversal_independent(
    g3_cases,
) -> None:
    specs = benchmark_module._numerical_boundary_v1_specs()
    chosen = (specs[0], specs[49], specs[50], specs[-1])
    regenerated = {
        case.case_id: case
        for case in (
            benchmark_module._generate_numerical_boundary_v1_case(2050, spec)
            for spec in reversed(chosen)
        )
    }
    original = {case.case_id: case for case in g3_cases}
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
            (2050, 5000, 1, 5, 501, 8, 3, 501, 0)
        ).generate_state(1, dtype=np.uint64)[0]
    )
    assert original[benchmark_module._numerical_boundary_v1_case_id(first)].case_seed == (
        expected_seed
    )


def test_g3_manifest_is_in_canonical_order(g3_cases) -> None:
    profile_index = {
        profile: index
        for index, profile in enumerate(
            benchmark_module._NUMERICAL_BOUNDARY_V1_PROFILE_ORDER
        )
    }
    keys = [
        (
            profile_index[case.profile_id],
            case.degree,
            case.replicate,
        )
        for case in g3_cases
    ]
    assert keys == sorted(keys)


def test_g3a_has_one_extreme_close_pair(g3_cases) -> None:
    cases = [case for case in g3_cases if case.profile_id == "G3a"]
    assert len(cases) == 50
    for case in cases:
        affine = np.column_stack((case.beta_values, case.gamma_values))
        delta = float(np.linalg.norm(affine[1] - affine[0]))
        assert 1e-4 <= delta <= 1e-3
        assert case.extreme_close_delta == pytest.approx(delta)
        assert case.close_pair_affine_separations == pytest.approx((delta,))
        assert abs(case.beta_values[1] - case.beta_values[0]) >= 0.25 * delta
        assert abs(case.gamma_values[1] - case.gamma_values[0]) >= 0.25 * delta


def test_g3b_has_two_extreme_close_pairs(g3_cases) -> None:
    cases = [case for case in g3_cases if case.profile_id == "G3b"]
    assert len(cases) == 50
    for case in cases:
        affine = np.column_stack((case.beta_values, case.gamma_values))
        separations = (
            float(np.linalg.norm(affine[1] - affine[0])),
            float(np.linalg.norm(affine[3] - affine[2])),
        )
        assert all(1e-4 <= separation <= 1e-3 for separation in separations)
        assert case.close_pair_affine_separations == pytest.approx(separations)
        assert all(
            abs(values[left] - values[right]) > 0.0
            for values in (case.beta_values, case.gamma_values)
            for left in range(len(values))
            for right in range(left + 1, len(values))
        )


def test_g3c_has_frozen_weight_range_allocation(g3_cases) -> None:
    cases = [case for case in g3_cases if case.profile_id == "G3c"]
    assert len(cases) == 50
    for case in cases:
        expected = _expected_weight_ratio(case.profile_id, case.replicate)
        assert case.weight_imbalance_ratio == expected
        assert case.weight_dynamic_range == pytest.approx(expected)


def test_g3d_has_frozen_coordinate_scale_allocation(g3_cases) -> None:
    cases = [case for case in g3_cases if case.profile_id == "G3d"]
    assert len(cases) == 50
    for case in cases:
        expected = _expected_coordinate_scale(case.replicate)
        assert case.coordinate_scale == expected
        assert np.all(np.isfinite(case.beta_values))
        assert np.all(np.isfinite(case.gamma_values))
        assert np.all(case.a_values != 0.0)


def test_g3e_has_close_pair_and_frozen_weight_allocation(g3_cases) -> None:
    cases = [case for case in g3_cases if case.profile_id == "G3e"]
    assert len(cases) == 50
    for case in cases:
        affine = np.column_stack((case.beta_values, case.gamma_values))
        delta = float(np.linalg.norm(affine[1] - affine[0]))
        assert 1e-3 <= delta <= 1e-2
        assert case.extreme_close_delta == pytest.approx(delta)
        expected = _expected_weight_ratio(case.profile_id, case.replicate)
        assert case.weight_imbalance_ratio == expected
        assert case.weight_dynamic_range == pytest.approx(expected)


def test_g3f_has_frozen_noise_construction(g3_cases) -> None:
    cases = [case for case in g3_cases if case.profile_id == "G3f"]
    assert len(cases) == 50
    for case in cases:
        multiplier = _expected_noise_multiplier(case.replicate)
        target = multiplier * 1e-8
        assert case.noise_multiplier == multiplier
        assert case.target_noise_norm == pytest.approx(target)
        assert case.coefficient_noise_norm == pytest.approx(
            target, rel=1e-6, abs=1e-15
        )
        assert case.clean_reference_available
        assert case.clean_polynomial is not None
        assert not case.exact_planted_decomposition
        assert not case.support_recovery_evaluable
        assert case.solver_evaluable
        assert case.evaluation_denominator_class == "noisy_non_exact_boundary"
        clean = np.asarray(case.clean_polynomial.normalized_vector(), dtype=float)
        noisy = np.asarray(case.polynomial.normalized_vector(), dtype=float)
        clean = clean / np.linalg.norm(clean)
        assert np.linalg.norm(clean) == pytest.approx(
            1.0, rel=1e-12, abs=1e-12
        )
        assert np.linalg.norm(noisy) == pytest.approx(
            1.0, rel=1e-12, abs=1e-12
        )
        assert np.linalg.norm(noisy - clean) == pytest.approx(
            target, rel=1e-6, abs=1e-15
        )


def test_g3_all_matching_representation_coordinates_are_strictly_distinct(
    g3_cases,
) -> None:
    for case in g3_cases:
        assert len(set(case.beta_values.tolist())) == case.planted_term_count
        assert len(set(case.gamma_values.tolist())) == case.planted_term_count


def _reference_pilot_ids(g3_cases) -> set[str]:
    selected = set()
    for profile_id, degree, replicate_class in (
        benchmark_module._NUMERICAL_BOUNDARY_V1_PILOT_CELLS
    ):
        eligible = [
            case
            for case in g3_cases
            if case.profile_id == profile_id and case.degree == degree
        ]
        if replicate_class is not None:
            start, end = replicate_class
            eligible = [
                case
                for case in eligible
                if start <= case.replicate <= end
            ]
        selected.add(
            min(
                eligible,
                key=lambda case: (
                    hashlib.sha256(
                        (
                            case.case_id
                            + "mixed5000_v1_G3_pilot20_seed2050"
                        ).encode("utf-8")
                    ).digest(),
                    case.case_id,
                ),
            ).case_id
        )
    return selected


def test_g3_pilot20_is_exact_subset_with_frozen_coverage(g3_cases) -> None:
    pilot = select_double_vandermonde_numerical_boundary_v1_pilot_cases(
        g3_cases
    )
    assert len(pilot) == 20
    assert len({case.case_id for case in pilot}) == 20
    assert {case.case_id for case in pilot} <= {
        case.case_id for case in g3_cases
    }
    assert {case.case_id for case in pilot} == _reference_pilot_ids(g3_cases)
    assert Counter(case.profile_id for case in pilot) == {
        "G3a": 4,
        "G3b": 4,
        "G3c": 3,
        "G3d": 3,
        "G3e": 3,
        "G3f": 3,
    }
    assert {case.degree for case in pilot} >= {20, 24}
    assert {
        case.weight_imbalance_ratio
        for case in pilot
        if case.profile_id == "G3c"
    } == {1e4, 1e5, 1e6}
    assert {
        case.coordinate_scale
        for case in pilot
        if case.profile_id == "G3d"
    } == {10.0, 30.0, 100.0}
    assert {
        case.weight_imbalance_ratio
        for case in pilot
        if case.profile_id == "G3e"
    } == {1e2, 1e3, 1e4}
    assert {
        case.noise_multiplier
        for case in pilot
        if case.profile_id == "G3f"
    } == {0.5, 1.0, 2.0}
    g3e = [case for case in pilot if case.profile_id == "G3e"]
    assert len(g3e) == 3
    assert all(
        (case.search_max_m, case.search_max_n) == (5, 5)
        for case in g3e
    )


def test_g3_pilot_selection_is_input_order_independent(g3_cases) -> None:
    forward = select_double_vandermonde_numerical_boundary_v1_pilot_cases(
        g3_cases
    )
    reverse = select_double_vandermonde_numerical_boundary_v1_pilot_cases(
        reversed(g3_cases)
    )
    assert [case.case_id for case in reverse] == [
        case.case_id for case in forward
    ]
    generated = generate_double_vandermonde_numerical_boundary_v1_pilot_cases()
    assert [case.case_id for case in generated] == [
        case.case_id for case in forward
    ]


def test_g3_pilot20_is_in_canonical_order(g3_cases) -> None:
    pilot = select_double_vandermonde_numerical_boundary_v1_pilot_cases(
        g3_cases
    )
    profile_index = {
        profile: index
        for index, profile in enumerate(
            benchmark_module._NUMERICAL_BOUNDARY_V1_PROFILE_ORDER
        )
    }
    keys = [
        (profile_index[case.profile_id], case.degree, case.replicate)
        for case in pilot
    ]
    assert keys == sorted(keys)
