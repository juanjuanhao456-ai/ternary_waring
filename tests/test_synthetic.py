import pytest

from ternary_waring import generate_waring_polynomial, ternary_monomials
from ternary_waring.polynomial import TernaryHomogeneousPolynomial


def test_single_cubic_factor_ordinary_vector() -> None:
    polynomial = generate_waring_polynomial(3, [1], [(1, 2, 3)])

    assert isinstance(polynomial, TernaryHomogeneousPolynomial)
    assert polynomial.ordinary_vector() == (
        1,
        6,
        9,
        12,
        36,
        27,
        8,
        36,
        54,
        27,
    )


def test_sum_of_two_quadratic_factors_ordinary_vector() -> None:
    polynomial = generate_waring_polynomial(
        2,
        weights=[1, 1],
        factors=[(1, 1, 0), (1, 0, 1)],
    )

    assert polynomial.ordinary_vector() == (2, 2, 2, 1, 0, 1)


def test_normalized_vector_satisfies_moment_formula() -> None:
    degree = 3
    weights = (2, 0.5, 1j)
    factors = ((1, 2, 3), (-1, 0.5, 2), (2j, 1, -1j))
    polynomial = generate_waring_polynomial(degree, weights, factors)

    expected = tuple(
        sum(
            weight * a**i * b**j * c**k
            for weight, (a, b, c) in zip(weights, factors)
        )
        for i, j, k in ternary_monomials(degree)
    )

    assert polynomial.normalized_vector() == pytest.approx(expected)


def test_weights_and_factors_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="same number"):
        generate_waring_polynomial(2, weights=[1, 2], factors=[(1, 0, 0)])
