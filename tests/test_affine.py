import pytest

from ternary_waring import (
    apolar_relations,
    dehomogenize_relation,
    dehomogenize_relations,
    generate_waring_polynomial,
)


def test_dehomogenize_x_minus_y_in_x_chart() -> None:
    relation = {(1, 0, 0): 1, (0, 1, 0): -1}

    assert dehomogenize_relation(relation, chart="x") == {
        (0, 0): 1,
        (1, 0): -1,
    }


def test_dehomogenize_quadratic_relation_in_x_chart() -> None:
    relation = {
        (2, 0, 0): 1,
        (1, 1, 0): 2,
        (1, 0, 1): -3,
        (0, 1, 1): 1,
    }

    assert dehomogenize_relation(relation, chart="x") == {
        (0, 0): 1,
        (1, 0): 2,
        (0, 1): -3,
        (1, 1): 1,
    }


@pytest.mark.parametrize(
    ("chart", "expected"),
    [
        (
            "y",
            {(2, 0): 1, (1, 0): 2, (1, 1): -3, (0, 1): 1},
        ),
        (
            "z",
            {(2, 0): 1, (1, 1): 2, (1, 0): -3, (0, 1): 1},
        ),
    ],
)
def test_dehomogenize_in_y_and_z_charts(chart: str, expected: dict) -> None:
    relation = {
        (2, 0, 0): 1,
        (1, 1, 0): 2,
        (1, 0, 1): -3,
        (0, 1, 1): 1,
    }

    assert dehomogenize_relation(relation, chart=chart) == expected


def test_invalid_chart_is_rejected() -> None:
    with pytest.raises(ValueError, match="'x', 'y', or 'z'"):
        dehomogenize_relation({(1, 0, 0): 1}, chart="w")


def test_dehomogenized_apolar_relations_vanish_at_affine_factor() -> None:
    polynomial = generate_waring_polynomial(3, [1], [(1, 2, 3)])
    homogeneous_relations, _ = apolar_relations(polynomial, 1)

    affine_relations = dehomogenize_relations(homogeneous_relations, chart="x")

    assert len(affine_relations) == 2
    for relation in affine_relations:
        value = sum(
            coefficient * 2**y_degree * 3**z_degree
            for (y_degree, z_degree), coefficient in relation.items()
        )
        assert value == pytest.approx(0.0, abs=1e-12)
