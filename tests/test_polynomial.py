import pytest

from ternary_waring.multi_index import ternary_monomials
from ternary_waring.polynomial import TernaryHomogeneousPolynomial


ORDINARY_COEFFICIENTS = {
    (3, 0, 0): 2,
    (2, 1, 0): -3,
    (1, 1, 1): 12,
    (0, 0, 3): 5,
}
EXPECTED_ORDINARY_VECTOR = (2, -3, 0, 0, 12, 0, 0, 0, 0, 5)
EXPECTED_NORMALIZED_VECTOR = (2, -1, 0, 0, 2, 0, 0, 0, 0, 5)


def test_ordinary_vector_uses_canonical_order() -> None:
    polynomial = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    assert polynomial.ordinary_vector() == EXPECTED_ORDINARY_VECTOR


def test_missing_coefficient_returns_zero() -> None:
    polynomial = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    assert polynomial.coefficient((2, 0, 1)) == 0


def test_degree_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected 3"):
        TernaryHomogeneousPolynomial(3, {(1, 1, 0): 4})


def test_from_ordinary_vector_round_trip() -> None:
    original = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    restored = TernaryHomogeneousPolynomial.from_ordinary_vector(
        original.degree, original.ordinary_vector()
    )

    assert restored.degree == original.degree
    assert restored.ordinary_vector() == original.ordinary_vector()


def test_external_coefficient_mapping_mutation_does_not_change_polynomial() -> None:
    coefficients = dict(ORDINARY_COEFFICIENTS)
    polynomial = TernaryHomogeneousPolynomial(3, coefficients)

    coefficients[(3, 0, 0)] = 99
    coefficients[(2, 0, 1)] = 7

    assert polynomial.ordinary_vector() == EXPECTED_ORDINARY_VECTOR


def test_basis_matches_canonical_ternary_monomials() -> None:
    polynomial = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    assert polynomial.basis == ternary_monomials(3)


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [
        ((3, 0, 0), 2),
        ((2, 1, 0), -1),
        ((1, 1, 1), 2),
        ((0, 0, 3), 5),
    ],
)
def test_normalized_coefficient(
    alpha: tuple[int, int, int], expected: int
) -> None:
    polynomial = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    assert polynomial.normalized_coefficient(alpha) == expected


def test_normalized_vector_uses_canonical_order() -> None:
    polynomial = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    assert polynomial.normalized_vector() == EXPECTED_NORMALIZED_VECTOR
    assert polynomial.ordinary_vector() == EXPECTED_ORDINARY_VECTOR


def test_from_normalized_vector_round_trip() -> None:
    original = TernaryHomogeneousPolynomial(3, ORDINARY_COEFFICIENTS)

    restored = TernaryHomogeneousPolynomial.from_normalized_vector(
        original.degree, original.normalized_vector()
    )

    assert restored.normalized_vector() == original.normalized_vector()
    assert restored.ordinary_vector() == original.ordinary_vector()
