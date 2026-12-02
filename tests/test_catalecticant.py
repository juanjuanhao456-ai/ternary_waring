import numpy as np
import pytest

from ternary_waring import build_catalecticant, generate_waring_polynomial


def test_single_cubic_linear_form_p1_catalecticant() -> None:
    polynomial = generate_waring_polynomial(3, [1], [(1, 2, 3)])

    matrix, row_basis, col_basis = build_catalecticant(polynomial, 1)

    assert row_basis == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert col_basis == (
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (0, 1, 1),
        (0, 0, 2),
    )
    np.testing.assert_allclose(
        matrix,
        [
            [1, 2, 3, 4, 6, 9],
            [2, 4, 6, 8, 12, 18],
            [3, 6, 9, 12, 18, 27],
        ],
    )
    assert np.linalg.matrix_rank(matrix) == 1


def test_sum_of_two_cubic_linear_forms_has_rank_at_most_two() -> None:
    polynomial = generate_waring_polynomial(
        3,
        weights=[1, 1],
        factors=[(1, 1, 0), (1, 0, 1)],
    )

    matrix, _, _ = build_catalecticant(polynomial, 1)

    assert np.linalg.matrix_rank(matrix) <= 2


def test_complementary_catalecticants_are_transposes() -> None:
    polynomial = generate_waring_polynomial(
        3,
        weights=[2, -1, 0.5j],
        factors=[(1, 2, 3), (-1, 1, 2), (2j, 1, -1)],
    )

    matrix_1_2, rows_1, cols_2 = build_catalecticant(polynomial, 1)
    matrix_2_1, rows_2, cols_1 = build_catalecticant(polynomial, 2)

    assert rows_1 == cols_1
    assert cols_2 == rows_2
    np.testing.assert_allclose(matrix_1_2, matrix_2_1.T)


@pytest.mark.parametrize("p", [-1, 4])
def test_invalid_degree_split_is_rejected(p: int) -> None:
    polynomial = generate_waring_polynomial(3, [1], [(1, 2, 3)])

    with pytest.raises(ValueError, match="0 <= p <= 3"):
        build_catalecticant(polynomial, p)


@pytest.mark.parametrize("p", range(4))
def test_catalecticant_shape(p: int) -> None:
    degree = 3
    q = degree - p
    polynomial = generate_waring_polynomial(degree, [1], [(1, 2, 3)])

    matrix, row_basis, col_basis = build_catalecticant(polynomial, p)

    expected_rows = (p + 1) * (p + 2) // 2
    expected_cols = (q + 1) * (q + 2) // 2
    assert matrix.shape == (expected_rows, expected_cols)
    assert len(row_basis) == expected_rows
    assert len(col_basis) == expected_cols
