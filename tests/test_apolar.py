import numpy as np
import pytest

from ternary_waring import (
    apolar_relations,
    build_catalecticant,
    generate_waring_polynomial,
    kernel_vector_to_polynomial,
)


def _relation_vector(relation: dict, basis: tuple) -> np.ndarray:
    return np.asarray([relation.get(alpha, 0) for alpha in basis])


def test_rank_one_cubic_has_two_linear_apolar_relations() -> None:
    polynomial = generate_waring_polynomial(3, [1], [(1, 2, 3)])
    matrix, expected_basis, _ = build_catalecticant(polynomial, 1)

    relations, basis = apolar_relations(polynomial, 1)

    assert basis == expected_basis
    assert len(relations) == 2
    for relation in relations:
        vector = _relation_vector(relation, basis)
        a, b, c = vector
        assert a + 2 * b + 3 * c == pytest.approx(0.0, abs=1e-12)
        assert np.linalg.norm(vector.T @ matrix) < 1e-10


def test_two_term_cubic_has_one_linear_apolar_relation() -> None:
    polynomial = generate_waring_polynomial(
        3,
        weights=[1, 1],
        factors=[(1, 1, 0), (1, 0, 1)],
    )
    matrix, _, _ = build_catalecticant(polynomial, 1)

    relations, basis = apolar_relations(polynomial, 1)

    assert len(relations) == 1
    vector = _relation_vector(relations[0], basis)
    assert np.linalg.norm(vector.T @ matrix) < 1e-10


def test_kernel_vector_conversion_omits_near_zero_coefficients() -> None:
    basis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    relation = kernel_vector_to_polynomial([1.0, 1e-14, -2j], basis)

    assert relation == {(1, 0, 0): 1.0, (0, 0, 1): -2j}


def test_kernel_vector_and_basis_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="length"):
        kernel_vector_to_polynomial([1.0, 2.0], ((1, 0, 0),))
