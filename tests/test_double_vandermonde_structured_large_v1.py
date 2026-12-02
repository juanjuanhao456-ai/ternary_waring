"""Fast manifest checks for the 1000-case structured-large-v1 suite."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_structured_large_v1_cases,
    validate_double_vandermonde_structured_large_v1_manifest,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)


@pytest.fixture(scope="module")
def large_v1_cases():
    return generate_double_vandermonde_structured_large_v1_cases()


def test_structured_large_v1_has_exact_approved_distributions(
    large_v1_cases,
) -> None:
    cases = large_v1_cases

    assert len(cases) == 1000
    assert len({case.case_id for case in cases}) == 1000
    assert len({case.case_seed for case in cases}) == 1000
    assert Counter(case.benchmark_layer for case in cases) == {
        "A": 300,
        "B": 240,
        "C": 200,
        "D": 120,
        "E": 40,
        "F": 100,
    }
    assert Counter(case.difficulty_class for case in cases) == {
        "normal": 540,
        "closer_nodes": 260,
        "weight_imbalance": 200,
    }
    assert Counter(case.degree for case in cases) == {
        3: 90,
        4: 90,
        5: 140,
        6: 90,
        7: 90,
        8: 190,
        9: 50,
        10: 50,
        12: 150,
        15: 60,
    }
    assert Counter(case.cost_class for case in cases) == {
        "cheap": 540,
        "medium": 330,
        "expensive": 130,
    }


def test_structured_large_v1_layer_profiles_are_exact(large_v1_cases) -> None:
    cases = large_v1_cases
    abc = [case for case in cases if case.benchmark_layer in {"A", "B", "C"}]
    assert all((case.search_max_m, case.search_max_n) == (3, 3) for case in abc)

    for degree in range(3, 9):
        for structure_class in benchmark_module._STRUCTURE_CLASSES:
            assert Counter(
                case.difficulty_class
                for case in cases
                if case.benchmark_layer == "A"
                and case.degree == degree
                and case.structure_class == structure_class
            ) == {"normal": 10}
            assert Counter(
                case.difficulty_class
                for case in cases
                if case.benchmark_layer == "B"
                and case.degree == degree
                and case.structure_class == structure_class
            ) == {"closer_nodes": 4, "weight_imbalance": 4}

    for degree in (9, 10, 12, 15):
        for structure_class in benchmark_module._STRUCTURE_CLASSES:
            assert Counter(
                case.difficulty_class
                for case in cases
                if case.benchmark_layer == "C"
                and case.degree == degree
                and case.structure_class == structure_class
            ) == {
                "normal": 4,
                "closer_nodes": 3,
                "weight_imbalance": 3,
            }

    assert Counter(
        (case.degree, case.true_m, case.true_n, case.true_nnz)
        for case in cases
        if case.benchmark_layer == "D"
    ) == Counter(
        {
            (degree, m, n, nnz): 10
            for degree in (5, 8, 12)
            for m, n, nnz in (
                (3, 3, 5),
                (3, 4, 6),
                (4, 3, 6),
                (4, 4, 7),
            )
        }
    )
    assert Counter(
        (case.degree, case.true_m, case.true_n, case.true_nnz)
        for case in cases
        if case.benchmark_layer == "E"
    ) == Counter(
        {
            (degree, m, n, nnz): 5
            for degree in (5, 8, 12, 15)
            for m, n, nnz in ((4, 5, 7), (5, 5, 8))
        }
    )

    expected_f = {
        ("F1", 1, 4, 4, "shared_b", "closer_nodes"),
        ("F2", 4, 1, 4, "shared_c", "closer_nodes"),
        ("F3", 4, 4, 4, "fully_distinct", "closer_nodes"),
        ("F4", 3, 4, 6, "random_sparse", "closer_nodes"),
        ("F5", 4, 3, 6, "random_sparse", "weight_imbalance"),
    }
    for degree in (8, 12):
        assert Counter(
            (
                case.profile_id,
                case.true_m,
                case.true_n,
                case.true_nnz,
                case.structure_class,
                case.difficulty_class,
            )
            for case in cases
            if case.benchmark_layer == "F" and case.degree == degree
        ) == Counter({profile: 10 for profile in expected_f})

    for case in cases:
        assert case.search_max_m is not None
        assert case.search_max_n is not None
        assert case.search_max_m >= case.true_m
        assert case.search_max_n >= case.true_n
        if case.benchmark_layer in {"D", "E", "F"}:
            assert (case.search_max_m, case.search_max_n) == (
                case.true_m,
                case.true_n,
            )


def test_structured_large_v1_is_reproducible_and_seeded_by_full_identity(
    large_v1_cases,
) -> None:
    regenerated = generate_double_vandermonde_structured_large_v1_cases(2040)
    assert [case.case_id for case in regenerated] == [
        case.case_id for case in large_v1_cases
    ]
    assert [case.case_seed for case in regenerated] == [
        case.case_seed for case in large_v1_cases
    ]
    for left, right in zip(large_v1_cases, regenerated):
        assert left.true_support == right.true_support
        np.testing.assert_array_equal(left.true_b, right.true_b)
        np.testing.assert_array_equal(left.true_c, right.true_c)
        np.testing.assert_array_equal(left.true_Gamma, right.true_Gamma)

    specs = benchmark_module._structured_large_v1_specs()
    selected_specs = tuple(specs[index] for index in (0, 299, 300, 539, 740, 999))
    reversed_cases = [
        benchmark_module._generate_structured_large_v1_case(2040, spec)
        for spec in reversed(selected_specs)
    ]
    reversed_by_id = {case.case_id: case for case in reversed_cases}
    for spec in selected_specs:
        expected = benchmark_module._generate_structured_large_v1_case(2040, spec)
        actual = reversed_by_id[expected.case_id]
        assert actual.case_seed == expected.case_seed
        np.testing.assert_array_equal(actual.true_Gamma, expected.true_Gamma)

    changed = benchmark_module._generate_structured_large_v1_case(
        2041, selected_specs[0]
    )
    original = benchmark_module._generate_structured_large_v1_case(
        2040, selected_specs[0]
    )
    assert changed.case_seed != original.case_seed
    assert not np.array_equal(changed.true_b, original.true_b)


def test_structured_large_v1_supports_and_polynomials_are_consistent(
    large_v1_cases,
) -> None:
    for case in large_v1_cases:
        support = set(case.true_support)
        active_rows = {p for p, _ in support}
        active_columns = {q for _, q in support}

        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert support == {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0.0
        }
        if case.structure_class == "shared_b":
            assert active_rows == {0}
            assert active_columns == set(range(case.true_n))
        elif case.structure_class == "shared_c":
            assert active_rows == set(range(case.true_m))
            assert active_columns == {0}
        elif case.structure_class == "l_shape":
            assert (case.true_m, case.true_n, case.true_nnz) == (2, 2, 3)
            assert active_rows == {0, 1}
            assert active_columns == {0, 1}
        elif case.structure_class == "fully_distinct":
            assert len(active_rows) == case.true_m
            assert len(active_columns) == case.true_n
            assert all(sum(p == row for p, _ in support) == 1 for row in active_rows)
            assert all(
                sum(q == column for _, q in support) == 1
                for column in active_columns
            )
        else:
            assert case.structure_class == "random_sparse"
            assert active_rows == set(range(case.true_m))
            assert active_columns == set(range(case.true_n))

        polynomial_moments, polynomial_indices = polynomial_to_moment_vector(
            case.polynomial
        )
        parameter_moments, parameter_indices = moments_from_parameters(
            case.degree,
            case.true_b,
            case.true_c,
            case.true_Gamma,
        )
        assert polynomial_indices == parameter_indices
        np.testing.assert_allclose(
            polynomial_moments,
            parameter_moments,
            rtol=1e-12,
            atol=1e-12,
        )


def test_structured_large_v1_validator_rejects_metadata_drift(
    large_v1_cases,
) -> None:
    invalid = list(large_v1_cases)
    invalid[0] = replace(invalid[0], search_max_m=1)

    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_double_vandermonde_structured_large_v1_manifest(invalid)

    validate_double_vandermonde_structured_large_v1_manifest(large_v1_cases)


def test_structured_large_v1_pilot40_manifest_is_the_approved_subset(
    large_v1_cases,
) -> None:
    pilot_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "structured_large_v1_pilot40_seed2040.txt"
    )
    pilot_ids = [
        line.strip()
        for line in pilot_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    manifest = {case.case_id: case for case in large_v1_cases}

    assert len(pilot_ids) == 40
    assert len(set(pilot_ids)) == 40
    assert set(pilot_ids) <= set(manifest)
    pilot_cases = [manifest[case_id] for case_id in pilot_ids]
    assert Counter(case.benchmark_layer for case in pilot_cases) == {
        "A": 4,
        "B": 4,
        "C": 6,
        "D": 10,
        "E": 8,
        "F": 8,
    }

    assert {
        (case.degree, case.true_m, case.true_n)
        for case in pilot_cases
        if case.benchmark_layer == "E"
    } == {
        (degree, m, n)
        for degree in (5, 8, 12, 15)
        for m, n in ((4, 5), (5, 5))
    }
    assert {
        case.profile_id
        for case in pilot_cases
        if case.benchmark_layer == "F"
    } == {"F1", "F2", "F3", "F4", "F5"}
    assert len({case.replicate for case in pilot_cases}) > 1
