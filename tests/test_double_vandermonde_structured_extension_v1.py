"""Deterministic manifest checks for mixed5000-v1 S2 and its pilot60."""

from collections import Counter
from dataclasses import replace
import hashlib

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_structured_extension_v1_cases,
    select_double_vandermonde_structured_extension_v1_pilot_cases,
    validate_double_vandermonde_structured_extension_v1_manifest,
)
from ternary_waring.double_vandermonde_sparse.moments import (
    moments_from_parameters,
    polynomial_to_moment_vector,
)


@pytest.fixture(scope="module")
def s2_cases():
    return generate_double_vandermonde_structured_extension_v1_cases()


def _reference_largest_remainder(sizes, capacities, quota, priority):
    total_size = sum(sizes.values())
    allocation = {
        key: min(capacities[key], (size * quota) // total_size)
        for key, size in sizes.items()
    }
    remaining = quota - sum(allocation.values())
    while remaining:
        candidates = [
            key for key in sizes if allocation[key] < capacities[key]
        ]
        candidates.sort(
            key=lambda key: (
                -((sizes[key] * quota) % total_size),
                priority(key),
            )
        )
        progress = min(remaining, len(candidates))
        for key in candidates[:progress]:
            allocation[key] += 1
        remaining -= progress
    return allocation


def test_s2_manifest_has_exact_layer_and_difficulty_quotas(s2_cases) -> None:
    assert len(s2_cases) == 1500
    assert len({case.case_id for case in s2_cases}) == 1500
    assert len({case.case_seed for case in s2_cases}) == 1500
    assert Counter(case.benchmark_layer for case in s2_cases) == {
        "S2a": 900,
        "S2b": 400,
        "S2c": 150,
        "S2d": 50,
    }
    assert Counter(case.difficulty_class for case in s2_cases) == {
        "normal": 755,
        "closer_nodes": 410,
        "weight_imbalance": 335,
    }
    assert {
        layer: Counter(
            case.difficulty_class
            for case in s2_cases
            if case.benchmark_layer == layer
        )
        for layer in ("S2a", "S2b", "S2c", "S2d")
    } == {
        "S2a": Counter(normal=500, closer_nodes=220, weight_imbalance=180),
        "S2b": Counter(normal=180, closer_nodes=130, weight_imbalance=90),
        "S2c": Counter(normal=60, closer_nodes=45, weight_imbalance=45),
        "S2d": Counter(normal=15, closer_nodes=15, weight_imbalance=20),
    }


def test_s2_profiles_codes_costs_and_degrees_are_frozen(s2_cases) -> None:
    assert Counter(case.degree for case in s2_cases) == {
        6: 80,
        8: 120,
        10: 180,
        12: 300,
        15: 300,
        18: 180,
        20: 300,
        24: 40,
    }
    assert Counter(case.true_nnz for case in s2_cases) == {
        3: 225,
        4: 450,
        5: 265,
        6: 300,
        7: 200,
        8: 50,
        10: 10,
    }
    assert {
        layer: {case.profile_code for case in s2_cases if case.benchmark_layer == layer}
        for layer in ("S2a", "S2b", "S2c", "S2d")
    } == {
        "S2a": {201},
        "S2b": {202},
        "S2c": {203},
        "S2d": {204},
    }
    assert {
        layer: {case.subprofile_code for case in s2_cases if case.benchmark_layer == layer}
        for layer in ("S2a", "S2b", "S2c", "S2d")
    } == {
        "S2a": {20101, 20102, 20103, 20104},
        "S2b": {20201, 20202, 20203},
        "S2c": {20301, 20302, 20303},
        "S2d": {20401, 20402, 20403},
    }
    assert Counter(case.cost_class for case in s2_cases) == {
        "cheap": 900,
        "medium": 400,
        "expensive": 200,
    }
    assert all(
        (case.search_max_m, case.search_max_n) == (case.true_m, case.true_n)
        for case in s2_cases
    )


def test_s2_difficulty_assignment_is_loop_order_independent() -> None:
    base_specs = benchmark_module._structured_extension_v1_base_specs()
    forward = benchmark_module._assign_structured_extension_v1_difficulties(
        base_specs
    )
    reverse = benchmark_module._assign_structured_extension_v1_difficulties(
        reversed(base_specs)
    )
    assert {
        spec.base: spec.difficulty_class for spec in forward
    } == {
        spec.base: spec.difficulty_class for spec in reverse
    }

    first = forward[0]
    expected_hash = hashlib.sha256(
        (
            benchmark_module._structured_extension_v1_allocation_identity(
                first.base
            )
            + "mixed5000_v1_S2_difficulty_seed2050"
        ).encode("utf-8")
    ).digest()
    assert benchmark_module._stable_sha256_score(
        benchmark_module._structured_extension_v1_allocation_identity(
            first.base
        ),
        "mixed5000_v1_S2_difficulty_seed2050",
    ) == expected_hash


def test_s2_difficulty_uses_degree_subprofile_strata_and_hashed_replicates(
    s2_cases,
) -> None:
    base_specs = benchmark_module._structured_extension_v1_base_specs()
    actual_by_base = {
        (
            case.benchmark_layer,
            case.degree,
            case.subprofile_code,
            case.replicate,
        ): case.difficulty_class
        for case in s2_cases
    }
    for layer in benchmark_module._STRUCTURED_EXTENSION_V1_LAYERS:
        layer_specs = [spec for spec in base_specs if spec.layer == layer]
        strata = {}
        for spec in layer_specs:
            key = benchmark_module._structured_extension_v1_stratum_key(spec)
            assert key == (
                spec.degree,
                spec.profile_code,
                spec.subprofile_code,
            )
            strata.setdefault(key, []).append(spec)
        sizes = {key: len(specs) for key, specs in strata.items()}
        capacities = dict(sizes)
        expected_allocations = {}

        for difficulty in benchmark_module._STRUCTURED_EXTENSION_V1_DIFFICULTIES:
            quota = benchmark_module._STRUCTURED_EXTENSION_V1_DIFFICULTY_QUOTAS[
                layer
            ][difficulty]
            expected_allocations[difficulty] = _reference_largest_remainder(
                sizes,
                capacities,
                quota,
                priority=lambda key: key,
            )
            expected_counts = expected_allocations[difficulty]
            actual_counts = Counter(
                (
                    case.degree,
                    case.profile_code,
                    case.subprofile_code,
                )
                for case in s2_cases
                if case.benchmark_layer == layer
                and case.difficulty_class == difficulty
            )
            assert actual_counts == Counter(
                {key: count for key, count in expected_counts.items() if count}
            )
            for key, count in expected_counts.items():
                capacities[key] -= count

        for key, stratum_specs in strata.items():
            ordered = sorted(
                stratum_specs,
                key=lambda spec: hashlib.sha256(
                    (
                        benchmark_module._structured_extension_v1_allocation_identity(
                            spec
                        )
                        + "mixed5000_v1_S2_difficulty_seed2050"
                    ).encode("utf-8")
                ).digest(),
            )
            offset = 0
            for difficulty in benchmark_module._STRUCTURED_EXTENSION_V1_DIFFICULTIES:
                count = expected_allocations[difficulty][key]
                selected = ordered[offset:offset + count]
                assert all(
                    actual_by_base[
                        (
                            spec.layer,
                            spec.degree,
                            spec.subprofile_code,
                            spec.replicate,
                        )
                    ]
                    == difficulty
                    for spec in selected
                )
                offset += count
            assert offset == len(ordered)


def test_s2_case_generation_is_seeded_by_full_identity(s2_cases) -> None:
    specs = benchmark_module._structured_extension_v1_specs()
    selected = (specs[0], specs[899], specs[900], specs[1299], specs[-1])
    regenerated = {
        case.case_id: case
        for case in (
            benchmark_module._generate_structured_extension_v1_case(2050, spec)
            for spec in reversed(selected)
        )
    }
    original = {case.case_id: case for case in s2_cases}
    for case_id, actual in regenerated.items():
        expected = original[case_id]
        assert actual.case_seed == expected.case_seed
        assert actual.true_support == expected.true_support
        np.testing.assert_array_equal(actual.true_b, expected.true_b)
        np.testing.assert_array_equal(actual.true_c, expected.true_c)
        np.testing.assert_array_equal(actual.true_Gamma, expected.true_Gamma)

    changed = benchmark_module._generate_structured_extension_v1_case(
        2051, selected[0]
    )
    assert changed.case_seed != original[changed.case_id].case_seed


def test_s2_reuses_structured_node_weight_and_support_rules(s2_cases) -> None:
    for case in s2_cases:
        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert set(case.true_support) == {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0.0
        }
        if case.difficulty_class == "closer_nodes":
            for nodes in (case.true_b, case.true_c):
                if len(nodes) > 1:
                    gaps = np.diff(nodes)
                    assert np.all(
                        gaps >= benchmark_module._CLOSER_NODE_MIN_SEPARATION
                    )
                    assert np.all(
                        gaps <= benchmark_module._CLOSER_NODE_MAX_SEPARATION
                    )
        elif case.difficulty_class == "normal":
            for nodes in (case.true_b, case.true_c):
                if len(nodes) > 1:
                    assert np.all(
                        np.diff(nodes) >= benchmark_module._MIN_NODE_SEPARATION
                    )
        if case.difficulty_class == "weight_imbalance":
            weights = np.abs(case.true_Gamma[case.true_Gamma != 0.0])
            assert np.max(weights) / np.min(weights) == pytest.approx(10.0)

        active_rows = {p for p, _ in case.true_support}
        active_columns = {q for _, q in case.true_support}
        assert active_rows == set(range(case.true_m))
        assert active_columns == set(range(case.true_n))


def test_s2_polynomials_match_planted_parameters(s2_cases) -> None:
    sample_indices = (0, 224, 499, 899, 900, 1299, 1300, 1449, 1499)
    for index in sample_indices:
        case = s2_cases[index]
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


def test_s2_pilot60_has_exact_quotas_and_is_order_independent(s2_cases) -> None:
    pilot = select_double_vandermonde_structured_extension_v1_pilot_cases(
        s2_cases
    )
    reversed_pilot = (
        select_double_vandermonde_structured_extension_v1_pilot_cases(
            reversed(s2_cases)
        )
    )
    assert [case.case_id for case in reversed_pilot] == [
        case.case_id for case in pilot
    ]
    assert len(pilot) == 60
    assert len({case.case_id for case in pilot}) == 60
    assert Counter(case.benchmark_layer for case in pilot) == {
        "S2a": 24,
        "S2b": 18,
        "S2c": 12,
        "S2d": 6,
    }
    assert Counter(case.difficulty_class for case in pilot) == {
        "normal": 24,
        "closer_nodes": 20,
        "weight_imbalance": 16,
    }
    assert {
        layer: Counter(
            case.difficulty_class
            for case in pilot
            if case.benchmark_layer == layer
        )
        for layer in ("S2a", "S2b", "S2c", "S2d")
    } == {
        "S2a": Counter(normal=10, closer_nodes=8, weight_imbalance=6),
        "S2b": Counter(normal=7, closer_nodes=6, weight_imbalance=5),
        "S2c": Counter(normal=5, closer_nodes=4, weight_imbalance=3),
        "S2d": Counter(normal=2, closer_nodes=2, weight_imbalance=2),
    }

    expected_ids = set()
    for layer in benchmark_module._STRUCTURED_EXTENSION_V1_LAYERS:
        for difficulty in benchmark_module._STRUCTURED_EXTENSION_V1_DIFFICULTIES:
            quota = benchmark_module._STRUCTURED_EXTENSION_V1_PILOT_QUOTAS[
                layer
            ][difficulty]
            eligible = [
                case
                for case in s2_cases
                if case.benchmark_layer == layer
                and case.difficulty_class == difficulty
            ]
            ordered = sorted(
                eligible,
                key=lambda case: (
                    -case.degree,
                    -(case.true_m * case.true_n),
                    -case.true_nnz,
                    case.profile_code,
                    case.subprofile_code,
                    hashlib.sha256(
                        (
                            case.case_id
                            + "mixed5000_v1_S2_pilot60_seed2050"
                        ).encode("utf-8")
                    ).digest(),
                ),
            )
            expected_ids.update(case.case_id for case in ordered[:quota])
    assert {case.case_id for case in pilot} == expected_ids


def test_s2_validator_rejects_metadata_drift(s2_cases) -> None:
    invalid = list(s2_cases)
    invalid[0] = replace(invalid[0], subprofile_code=99999)
    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_double_vandermonde_structured_extension_v1_manifest(invalid)
