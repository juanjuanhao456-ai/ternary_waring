"""Deterministic manifest checks for scale-stress-v1."""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import pytest

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module
from ternary_waring.double_vandermonde_sparse.benchmark import (
    SCALE_STRESS_V1_SEED_NAMESPACE,
    benchmark_double_vandermonde_case,
    generate_double_vandermonde_scale_stress_v1_cases,
)
from ternary_waring.double_vandermonde_sparse.solver import (
    DoubleVandermondeSparseResult,
)


@pytest.fixture(scope="module")
def scale_stress_cases():
    return generate_double_vandermonde_scale_stress_v1_cases()


def test_scale_stress_manifest_counts_and_identity(scale_stress_cases) -> None:
    assert len(scale_stress_cases) == 80
    assert len({case.case_id for case in scale_stress_cases}) == 80
    assert len({case.case_seed for case in scale_stress_cases}) == 80
    assert Counter(case.profile_id for case in scale_stress_cases) == {
        "A": 25,
        "B": 21,
        "C": 13,
        "D": 8,
        "E": 13,
    }
    assert Counter(case.difficulty_class for case in scale_stress_cases) == {
        "normal": 65,
        "closer_nodes": 8,
        "weight_imbalance": 7,
    }
    assert SCALE_STRESS_V1_SEED_NAMESPACE == 6001


def test_scale_stress_manifest_is_canonical(scale_stress_cases) -> None:
    keys = [
        (
            case.profile_code,
            case.level_code,
            benchmark_module._SCALE_STRESS_V1_DIFFICULTY_CODES[
                case.difficulty_class
            ],
            case.replicate,
        )
        for case in scale_stress_cases
    ]
    assert keys == sorted(keys)


def test_preformal_baseline_adjustment_changes_only_bcd_degree(
    scale_stress_cases,
) -> None:
    expected_a_degrees = {
        "d024": 24,
        "d036": 36,
        "d048": 48,
        "d060": 60,
        "d080": 80,
        "d100": 100,
        "d120": 120,
    }
    expected_e_degrees = {"J1": 60, "J2": 80, "J3": 100, "J4": 120}
    for case in scale_stress_cases:
        if case.profile_id == "A":
            assert case.degree == expected_a_degrees[case.scale_level]
        elif case.profile_id in {"B", "C", "D"}:
            assert case.degree == 8
        else:
            assert case.degree == expected_e_degrees[case.scale_level]


def test_bcd_degree_adjustment_preserves_run_and_component_identity() -> None:
    for spec in benchmark_module._scale_stress_v1_specs():
        if spec.profile_id not in {"B", "C", "D"}:
            continue
        previous_degree_spec = replace(spec, degree=60)
        assert benchmark_module._scale_stress_v1_case_id(spec) == (
            benchmark_module._scale_stress_v1_case_id(previous_degree_spec)
        )
        for component in benchmark_module._SCALE_STRESS_V1_COMPONENT_CODES:
            assert benchmark_module._scale_stress_v1_component_entropy(
                2050, spec, component
            ) == benchmark_module._scale_stress_v1_component_entropy(
                2050, previous_degree_spec, component
            )


def test_scale_stress_regeneration_is_deterministic_and_order_independent(
    scale_stress_cases,
) -> None:
    regenerated = generate_double_vandermonde_scale_stress_v1_cases()
    reverse_specs = reversed(benchmark_module._scale_stress_v1_specs())
    reverse_generated = {
        case.case_id: case
        for case in (
            benchmark_module._generate_scale_stress_v1_case(2050, spec)
            for spec in reverse_specs
        )
    }
    for expected, actual in zip(scale_stress_cases, regenerated, strict=True):
        assert actual.case_id == expected.case_id
        assert actual.case_seed == expected.case_seed
        assert actual.planted_seed == expected.planted_seed
        assert actual.true_support == expected.true_support
        np.testing.assert_array_equal(actual.true_b, expected.true_b)
        np.testing.assert_array_equal(actual.true_c, expected.true_c)
        np.testing.assert_array_equal(actual.true_Gamma, expected.true_Gamma)
        reversed_case = reverse_generated[expected.case_id]
        assert reversed_case.case_seed == expected.case_seed
        np.testing.assert_array_equal(reversed_case.true_b, expected.true_b)
        np.testing.assert_array_equal(reversed_case.true_c, expected.true_c)
        np.testing.assert_array_equal(reversed_case.true_Gamma, expected.true_Gamma)


def test_scale_stress_seedsequence_convention_is_frozen(scale_stress_cases) -> None:
    first = scale_stress_cases[0]
    assert first.case_id == "ssv1_A_d024_normal_r00"
    expected_case_seed = int(
        np.random.SeedSequence((2050, 6001, 1, 1, 0, 0, 4)).generate_state(
            1, dtype=np.uint64
        )[0]
    )
    expected_planted_seed = int(
        np.random.SeedSequence((2050, 6001, 1, 0, 0, 0)).generate_state(
            1, dtype=np.uint64
        )[0]
    )
    assert first.case_seed == expected_case_seed
    assert first.planted_seed == expected_planted_seed


def test_scale_stress_structural_contract(scale_stress_cases) -> None:
    for case in scale_stress_cases:
        assert case.true_nnz <= case.true_m * case.true_n
        assert case.true_b.shape == (case.true_m,)
        assert case.true_c.shape == (case.true_n,)
        assert case.true_Gamma.shape == (case.true_m, case.true_n)
        assert len(case.true_support) == case.true_nnz
        assert np.count_nonzero(case.true_Gamma) == case.true_nnz
        assert {row for row, _ in case.true_support} == set(range(case.true_m))
        assert {column for _, column in case.true_support} == set(
            range(case.true_n)
        )
        assert set(case.true_support) == {
            (row, column)
            for row in range(case.true_m)
            for column in range(case.true_n)
            if case.true_Gamma[row, column] != 0.0
        }
        if case.difficulty_class == "weight_imbalance":
            magnitudes = np.abs(
                np.asarray([case.true_Gamma[cell] for cell in case.true_support])
            )
            assert np.max(magnitudes) / np.min(magnitudes) >= 10.0

    b_anchor = next(
        case
        for case in scale_stress_cases
        if case.profile_id == "B"
        and case.true_nnz == 8
        and case.difficulty_class == "normal"
        and case.replicate == 0
    )
    c_extreme = next(
        case
        for case in scale_stress_cases
        if case.profile_id == "C"
        and case.true_m == 12
        and case.difficulty_class == "normal"
        and case.replicate == 0
    )
    assert all(
        sum(row == expected for row, _ in b_anchor.true_support) == 1
        for expected in range(8)
    )
    assert all(
        sum(column == expected for _, column in b_anchor.true_support) == 1
        for expected in range(8)
    )
    assert all(
        sum(row == expected for row, _ in c_extreme.true_support) == 1
        for expected in range(12)
    )
    assert all(
        sum(column == expected for _, column in c_extreme.true_support) == 1
        for expected in range(12)
    )

    expected_bounds = {
        "A": lambda case: (4, 4),
        "B": lambda case: (8, 8),
        "C": lambda case: (case.true_m, case.true_n),
        "D": lambda case: (
            int(case.scale_level[1:]),
            int(case.scale_level[1:]),
        ),
        "E": lambda case: (case.true_m, case.true_n),
    }
    for case in scale_stress_cases:
        assert (case.search_max_m, case.search_max_n) == expected_bounds[
            case.profile_id
        ](case)


def test_profile_a_changes_only_degree_within_component_group(
    scale_stress_cases,
) -> None:
    groups = defaultdict(list)
    for case in scale_stress_cases:
        if case.profile_id == "A":
            groups[(case.difficulty_class, case.replicate)].append(case)
    for cases in groups.values():
        reference = cases[0]
        for case in cases[1:]:
            assert case.planted_seed == reference.planted_seed
            assert case.node_seed == reference.node_seed
            assert case.support_seed == reference.support_seed
            assert case.weight_seed == reference.weight_seed
            assert case.true_support == reference.true_support
            np.testing.assert_array_equal(case.true_b, reference.true_b)
            np.testing.assert_array_equal(case.true_c, reference.true_c)
            np.testing.assert_array_equal(case.true_Gamma, reference.true_Gamma)
            assert case.case_seed != reference.case_seed


def test_profile_b_has_fixed_nodes_and_nested_support_and_weights(
    scale_stress_cases,
) -> None:
    groups = defaultdict(list)
    for case in scale_stress_cases:
        if case.profile_id == "B":
            groups[(case.difficulty_class, case.replicate)].append(case)
    for cases in groups.values():
        cases.sort(key=lambda case: case.true_nnz)
        reference = cases[0]
        previous_cells: set[tuple[int, int]] = set()
        previous_weights: dict[tuple[int, int], float] = {}
        for case in cases:
            np.testing.assert_array_equal(case.true_b, reference.true_b)
            np.testing.assert_array_equal(case.true_c, reference.true_c)
            assert case.planted_seed == reference.planted_seed
            current_weights = {
                cell: float(case.true_Gamma[cell]) for cell in case.true_support
            }
            assert previous_cells < set(case.true_support) or not previous_cells
            assert all(
                current_weights[cell] == weight
                for cell, weight in previous_weights.items()
            )
            previous_cells = set(case.true_support)
            previous_weights = current_weights


def test_profile_c_uses_parent_node_prefixes_and_level_supports(
    scale_stress_cases,
) -> None:
    groups = defaultdict(list)
    for case in scale_stress_cases:
        if case.profile_id == "C":
            groups[(case.difficulty_class, case.replicate)].append(case)
    for cases in groups.values():
        cases.sort(key=lambda case: case.true_m)
        largest = cases[-1]
        reference_weights = np.asarray(
            [largest.true_Gamma[cell] for cell in largest.true_support]
        )
        for case in cases:
            np.testing.assert_array_equal(case.true_b, largest.true_b[: case.true_m])
            np.testing.assert_array_equal(case.true_c, largest.true_c[: case.true_n])
            assert case.planted_seed == largest.planted_seed
            assert case.node_seed == largest.node_seed
            assert case.weight_seed == largest.weight_seed
            assert len(case.true_support) == 12
            assert {row for row, _ in case.true_support} == set(
                range(case.true_m)
            )
            assert {column for _, column in case.true_support} == set(
                range(case.true_n)
            )
            np.testing.assert_array_equal(
                np.asarray([case.true_Gamma[cell] for cell in case.true_support]),
                reference_weights,
            )
        assert len({case.support_seed for case in cases}) == len(cases)


def test_profile_d_has_two_exact_paired_planted_identities(
    scale_stress_cases,
) -> None:
    cases = [case for case in scale_stress_cases if case.profile_id == "D"]
    assert Counter(case.paired_identity_index for case in cases) == {0: 4, 1: 4}
    assert {case.search_max_m for case in cases} == {6, 8, 10, 12}
    for identity in (0, 1):
        paired = [
            case for case in cases if case.paired_identity_index == identity
        ]
        reference = paired[0]
        assert len({case.case_id for case in paired}) == 4
        assert len({case.case_seed for case in paired}) == 4
        assert len({case.planted_seed for case in paired}) == 1
        assert {
            (
                case.degree,
                case.true_m,
                case.true_n,
                case.true_nnz,
                case.difficulty_class,
                case.replicate,
            )
            for case in paired
        } == {(8, 6, 6, 12, "normal", identity)}
        for case in paired[1:]:
            assert case.paired_group_id == reference.paired_group_id
            assert case.true_support == reference.true_support
            np.testing.assert_array_equal(case.true_b, reference.true_b)
            np.testing.assert_array_equal(case.true_c, reference.true_c)
            np.testing.assert_array_equal(case.true_Gamma, reference.true_Gamma)
            np.testing.assert_array_equal(
                case.polynomial.ordinary_vector(),
                reference.polynomial.ordinary_vector(),
            )


def test_profile_e_combined_points_are_frozen(scale_stress_cases) -> None:
    expected = {
        "J1": (60, 16, 8, 8),
        "J2": (80, 20, 10, 10),
        "J3": (100, 24, 10, 10),
        "J4": (120, 32, 12, 12),
    }
    cases = [case for case in scale_stress_cases if case.profile_id == "E"]
    for case in cases:
        assert (
            case.degree,
            case.true_nnz,
            case.true_m,
            case.search_max_m,
        ) == expected[case.scale_level]
        assert case.true_m == case.true_n
        assert case.search_max_m == case.search_max_n
    planted_groups = {
        (case.scale_level, case.difficulty_class, case.replicate): case.planted_seed
        for case in cases
    }
    assert len(set(planted_groups.values())) == len(planted_groups)


def test_fixed_grid_case_evaluates_only_the_requested_candidate(
    scale_stress_cases, monkeypatch
) -> None:
    case = next(case for case in scale_stress_cases if case.profile_id == "B")
    captured = {}

    def fake_fixed_solver(poly, m, n, **kwargs):
        captured.update(poly=poly, m=m, n=n, kwargs=kwargs)
        return DoubleVandermondeSparseResult(
            success=True,
            b=case.true_b.copy(),
            c=case.true_c.copy(),
            Gamma=case.true_Gamma.copy(),
            support=case.true_support,
            nnz=case.true_nnz,
            residual_norm=0.0,
            best_restart=0,
            history=[],
            message="fixed candidate completed",
            reconstructed=case.polynomial,
            polynomial_residual=0.0,
            best_initialization_index=0,
            requested_n_starts=8,
            executed_n_starts=8,
            adaptive_multistart=True,
        )

    def unexpected_auto_grid(*args, **kwargs):
        raise AssertionError("fixed-grid execution entered automatic search")

    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_polynomial_auto_init",
        fake_fixed_solver,
    )
    monkeypatch.setattr(
        benchmark_module,
        "solve_double_vandermonde_auto_mn",
        unexpected_auto_grid,
    )
    result = benchmark_double_vandermonde_case(
        case,
        max_m=case.search_max_m,
        max_n=case.search_max_n,
        n_starts=8,
        residual_tol=1e-8,
        optimizer_gtol=1e-12,
        catalecticant_guided_pruning=True,
        adaptive_multistart=True,
        fixed_grid=True,
    )

    assert captured["poly"] is case.polynomial
    assert (captured["m"], captured["n"]) == (
        case.search_max_m,
        case.search_max_n,
    )
    assert captured["kwargs"]["n_starts"] == 8
    assert captured["kwargs"]["residual_tol"] == 1e-8
    assert captured["kwargs"]["optimizer_gtol"] == 1e-12
    assert captured["kwargs"]["adaptive_multistart"] is True
    assert result.success is True
    assert (result.selected_m, result.selected_n) == (
        case.search_max_m,
        case.search_max_n,
    )
    assert result.successful_grid_count == 1
