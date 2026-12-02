import numpy as np
import pytest

from ternary_waring import (
    build_catalecticant,
    generate_waring_polynomial,
    left_nullspace,
    right_nullspace,
    svd_diagnostics,
)
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound


def test_rank_one_catalecticant_diagnostics_and_nullspaces() -> None:
    polynomial = generate_waring_polynomial(3, [1], [(1, 2, 3)])
    matrix, _, _ = build_catalecticant(polynomial, 1)

    diagnostics = svd_diagnostics(matrix)
    right_kernel = right_nullspace(matrix)
    left_kernel = left_nullspace(matrix)

    assert diagnostics.numerical_rank == 1
    assert diagnostics.tolerance == pytest.approx(
        1e-10 * diagnostics.singular_values[0]
    )
    assert right_kernel.shape == (6, 5)
    assert left_kernel.shape == (3, 2)
    assert np.linalg.norm(matrix @ right_kernel) < 1e-10
    assert np.linalg.norm(left_kernel.T @ matrix) < 1e-10


def test_two_term_catalecticant_has_numerical_rank_two() -> None:
    polynomial = generate_waring_polynomial(
        3,
        weights=[1, 1],
        factors=[(1, 1, 0), (1, 0, 1)],
    )
    matrix, _, _ = build_catalecticant(polynomial, 1)

    assert svd_diagnostics(matrix).numerical_rank == 2


def test_zero_matrix_has_full_left_and_right_nullspaces() -> None:
    matrix = np.zeros((2, 3))

    diagnostics = svd_diagnostics(matrix)
    right_kernel = right_nullspace(matrix)
    left_kernel = left_nullspace(matrix)

    np.testing.assert_array_equal(diagnostics.singular_values, [0.0, 0.0])
    assert diagnostics.tolerance == 0.0
    assert diagnostics.numerical_rank == 0
    assert right_kernel.shape == (3, 3)
    assert left_kernel.shape == (2, 2)
    np.testing.assert_allclose(matrix @ right_kernel, 0.0)
    np.testing.assert_allclose(left_kernel.T @ matrix, 0.0)


def test_explicit_tolerance_controls_detected_rank() -> None:
    matrix = np.diag([1.0, 1e-12])

    diagnostics = svd_diagnostics(matrix, rtol=1e-10, atol=0.0)

    assert diagnostics.tolerance == pytest.approx(1e-10)
    assert diagnostics.numerical_rank == 1


@pytest.mark.parametrize(
    "function", [svd_diagnostics, right_nullspace, left_nullspace]
)
@pytest.mark.parametrize("matrix", [np.array([1, 2, 3]), np.zeros((2, 2, 2))])
def test_non_matrix_input_is_rejected(function, matrix: np.ndarray) -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        function(matrix)


# ---- Phase 11A: Catalecticant rank lower bound ----


def test_catalecticant_rank_lower_bound_rank_3() -> None:
    """Rank-3 quartic should give lower bound 3."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    lower_bound, ranks_by_p = catalecticant_rank_lower_bound(poly)

    assert lower_bound == 3
    assert set(ranks_by_p.keys()) == set(range(5))  # p = 0..4


def test_catalecticant_rank_lower_bound_rank_1() -> None:
    """Rank-1 quartic should give lower bound 1."""
    poly = generate_waring_polynomial(
        4,
        weights=[1],
        factors=[(1, 2, 3)],
    )

    lower_bound, ranks_by_p = catalecticant_rank_lower_bound(poly)

    assert lower_bound == 1
    assert set(ranks_by_p.keys()) == set(range(5))
