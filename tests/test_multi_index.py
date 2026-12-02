import pytest

from ternary_waring.multi_index import (
    monomial_index_map,
    multinomial_coefficient,
    ternary_monomials,
    total_degree,
    validate_multi_index,
)


EXPECTED_MONOMIALS = {
    0: ((0, 0, 0),),
    1: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    2: ((2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)),
    3: (
        (3, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (1, 1, 1),
        (1, 0, 2),
        (0, 3, 0),
        (0, 2, 1),
        (0, 1, 2),
        (0, 0, 3),
    ),
}


@pytest.mark.parametrize(("degree", "expected"), EXPECTED_MONOMIALS.items())
def test_ternary_monomials_exact_order(degree: int, expected: tuple) -> None:
    assert ternary_monomials(degree) == expected


@pytest.mark.parametrize("degree", range(9))
def test_ternary_monomials_count_degree_and_uniqueness(degree: int) -> None:
    monomials = ternary_monomials(degree)

    assert len(monomials) == (degree + 1) * (degree + 2) // 2
    assert all(total_degree(alpha) == degree for alpha in monomials)
    assert len(set(monomials)) == len(monomials)


def test_validate_multi_index_returns_canonical_tuple() -> None:
    assert validate_multi_index([2, 1, 0]) == (2, 1, 0)


@pytest.mark.parametrize("degree", [-1, -10])
def test_ternary_monomials_rejects_negative_degree(degree: int) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        ternary_monomials(degree)


@pytest.mark.parametrize("degree", [1.0, "2", True, None])
def test_ternary_monomials_rejects_noninteger_degree(degree: object) -> None:
    with pytest.raises(TypeError, match="integer"):
        ternary_monomials(degree)  # type: ignore[arg-type]


@pytest.mark.parametrize("alpha", [(1, 2), (1, 2, 3, 4), ()])
def test_validate_multi_index_rejects_malformed_length(alpha: tuple) -> None:
    with pytest.raises(ValueError, match="exactly 3"):
        validate_multi_index(alpha)


@pytest.mark.parametrize("alpha", [3, None])
def test_validate_multi_index_rejects_noniterable(alpha: object) -> None:
    with pytest.raises(TypeError, match="iterable"):
        validate_multi_index(alpha)  # type: ignore[arg-type]


@pytest.mark.parametrize("alpha", [(1, -1, 0), (-1, 0, 0)])
def test_validate_multi_index_rejects_negative_entry(alpha: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        validate_multi_index(alpha)


@pytest.mark.parametrize("alpha", [(1.0, 0, 0), (True, 0, 0), ("1", 0, 0)])
def test_validate_multi_index_rejects_noninteger_entry(alpha: tuple) -> None:
    with pytest.raises(TypeError, match="integers"):
        validate_multi_index(alpha)


def test_monomial_index_map_uses_canonical_order() -> None:
    assert monomial_index_map(1) == {(1, 0, 0): 0, (0, 1, 0): 1, (0, 0, 1): 2}


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [
        ((3, 0, 0), 1),
        ((2, 1, 0), 3),
        ((1, 1, 1), 6),
        ((2, 2, 0), 6),
    ],
)
def test_multinomial_coefficient(alpha: tuple[int, int, int], expected: int) -> None:
    assert multinomial_coefficient(alpha) == expected
