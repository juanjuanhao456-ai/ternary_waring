"""Tests for the synthetic certified case generator."""

import numpy as np
import pytest

from ternary_waring import generate_waring_polynomial, TernaryHomogeneousPolynomial
from ternary_waring.benchmark_generators import (
    SyntheticCase,
    _is_projectively_equivalent,
    _sample_factors,
    _sample_weights,
    derive_case_seed,
    generate_synthetic_case,
    generate_synthetic_cases,
    make_case_id,
)


# ---------------------------------------------------------------------------
# case_id formatting
# ---------------------------------------------------------------------------

def test_make_case_id_format() -> None:
    cid = make_case_id(4, 3, 7)
    assert cid == "d04_r03_i0007"


def test_make_case_id_zero_padded() -> None:
    assert make_case_id(1, 1, 0) == "d01_r01_i0000"
    assert make_case_id(12, 10, 999) == "d12_r10_i0999"


# ---------------------------------------------------------------------------
# seed derivation
# ---------------------------------------------------------------------------

def test_derive_case_seed_deterministic() -> None:
    s1 = derive_case_seed(2026, 4, 3, 7)
    s2 = derive_case_seed(2026, 4, 3, 7)
    assert s1 == s2


def test_derive_case_seed_different_params_yield_different_seeds() -> None:
    s1 = derive_case_seed(2026, 4, 3, 0)
    s2 = derive_case_seed(2026, 4, 3, 1)
    assert s1 != s2


def test_derive_case_seed_type_is_int() -> None:
    s = derive_case_seed(42, 3, 2, 0)
    assert isinstance(s, int)


# ---------------------------------------------------------------------------
# weight sampling
# ---------------------------------------------------------------------------

def test_sample_weights_count() -> None:
    rng = np.random.default_rng(0)
    w = _sample_weights(rng, 3)
    assert len(w) == 3
    assert all(isinstance(x, float) for x in w)


def test_sample_weights_no_zero() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = _sample_weights(rng, 5)
        assert all(x != 0.0 for x in w)


# ---------------------------------------------------------------------------
# projective equivalence
# ---------------------------------------------------------------------------

def test_is_projectively_equivalent_true() -> None:
    assert _is_projectively_equivalent((1.0, 2.0, 3.0), (2.0, 4.0, 6.0))
    assert _is_projectively_equivalent((-1.0, 0.0, 2.0), (2.0, 0.0, -4.0))


def test_is_projectively_equivalent_false() -> None:
    assert not _is_projectively_equivalent((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert not _is_projectively_equivalent((1.0, 2.0, 3.0), (1.0, 2.0, 4.0))


def test_is_projectively_equivalent_both_zero_components_ignored() -> None:
    assert _is_projectively_equivalent((0.0, 1.0, 2.0), (0.0, 2.0, 4.0))


# ---------------------------------------------------------------------------
# factor sampling
# ---------------------------------------------------------------------------

def test_sample_factors_count() -> None:
    rng = np.random.default_rng(0)
    f = _sample_factors(rng, 3)
    assert len(f) == 3
    assert all(len(v) == 3 for v in f)


def test_sample_factors_no_zero() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        f = _sample_factors(rng, 5)
        assert all((a != 0 or b != 0 or c != 0) for a, b, c in f)


def test_sample_factors_no_projective_duplicates() -> None:
    rng = np.random.default_rng(42)
    for _ in range(20):
        f = _sample_factors(rng, 5)
        for i in range(len(f)):
            for j in range(i + 1, len(f)):
                assert not _is_projectively_equivalent(f[i], f[j])


# ---------------------------------------------------------------------------
# generate_synthetic_case
# ---------------------------------------------------------------------------

def test_generate_synthetic_case_basic() -> None:
    sc = generate_synthetic_case(degree=4, rank=3, global_seed=2026, case_index=0)
    assert isinstance(sc, SyntheticCase)
    assert sc.case_id == "d04_r03_i0000"
    assert sc.degree == 4
    assert sc.true_rank == 3
    assert isinstance(sc.polynomial, TernaryHomogeneousPolynomial)
    assert isinstance(sc.catalecticant_lower_bound, int)
    assert isinstance(sc.rank_certified, bool)


def test_same_case_reproducible() -> None:
    """Same (global_seed, degree, rank, case_index) produces identical case."""
    sc1 = generate_synthetic_case(4, 3, 2026, 7)
    sc2 = generate_synthetic_case(4, 3, 2026, 7)

    assert sc1.case_id == sc2.case_id
    assert sc1.seed == sc2.seed
    assert sc1.weights == sc2.weights
    assert sc1.factors == sc2.factors
    assert sc1.true_rank == sc2.true_rank
    assert sc1.catalecticant_lower_bound == sc2.catalecticant_lower_bound
    assert sc1.rank_certified == sc2.rank_certified
    assert np.allclose(
        sc1.polynomial.ordinary_vector(),
        sc2.polynomial.ordinary_vector(),
    )


def test_case_independent_of_generation_order() -> None:
    """Case index=7 is identical whether generated alone or in a batch."""
    sc_alone = generate_synthetic_case(4, 3, 2026, 7)

    batch = generate_synthetic_cases([4], [3], 10, global_seed=2026)
    sc_batch = batch[7]  # index 7 in the batch

    assert sc_alone.case_id == sc_batch.case_id
    assert sc_alone.seed == sc_batch.seed
    assert sc_alone.weights == sc_batch.weights
    assert sc_alone.factors == sc_batch.factors
    assert np.allclose(
        sc_alone.polynomial.ordinary_vector(),
        sc_batch.polynomial.ordinary_vector(),
    )


def test_different_case_ids_differ() -> None:
    sc0 = generate_synthetic_case(4, 3, 2026, 0)
    sc1 = generate_synthetic_case(4, 3, 2026, 1)
    assert sc0.case_id != sc1.case_id
    # Highly likely that content differs too.
    assert sc0.factors != sc1.factors


def test_no_zero_factor() -> None:
    sc = generate_synthetic_case(4, 3, 2026, 0)
    for a, b, c in sc.factors:
        assert not (a == 0 and b == 0 and c == 0)


def test_no_projective_duplicates() -> None:
    sc = generate_synthetic_case(4, 3, 2026, 0)
    factors = sc.factors
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            assert not _is_projectively_equivalent(factors[i], factors[j])


def test_no_zero_weight() -> None:
    sc = generate_synthetic_case(4, 3, 2026, 0)
    assert all(w != 0.0 for w in sc.weights)


def test_polynomial_matches_ground_truth() -> None:
    sc = generate_synthetic_case(4, 3, 2026, 5)
    # Re-generate the polynomial from the stored weights & factors.
    ref_poly = generate_waring_polynomial(sc.degree, sc.weights, sc.factors)
    assert np.allclose(
        sc.polynomial.ordinary_vector(),
        ref_poly.ordinary_vector(),
    )


def test_certification_flag() -> None:
    sc = generate_synthetic_case(4, 3, 2026, 0)
    expected = (sc.catalecticant_lower_bound == sc.true_rank)
    assert sc.rank_certified == expected


# ---------------------------------------------------------------------------
# batch generator
# ---------------------------------------------------------------------------

def test_batch_size() -> None:
    cases = generate_synthetic_cases([3, 4], [1, 2], 3, global_seed=123)
    # 2 degrees * 2 ranks * 3 samples = 12
    assert len(cases) == 12


def test_batch_all_case_ids_unique() -> None:
    cases = generate_synthetic_cases([3, 4], [1, 2, 3], 2, global_seed=456)
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids))


def test_batch_all_synthetic_case_type() -> None:
    cases = generate_synthetic_cases([3], [2], 2, global_seed=1)
    assert all(isinstance(c, SyntheticCase) for c in cases)


def test_batch_iteration_order() -> None:
    """Batch visits degree outer, rank middle, case_index inner."""
    cases = generate_synthetic_cases([3, 5], [1, 2], 2, global_seed=99)
    idx = 0
    for degree in [3, 5]:
        for rank in [1, 2]:
            for case_index in range(2):
                c = cases[idx]
                assert c.degree == degree
                assert c.true_rank == rank
                assert c.case_id == make_case_id(degree, rank, case_index)
                idx += 1
