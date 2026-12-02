import numpy as np
import pytest

from ternary_waring import generate_waring_polynomial, TernaryHomogeneousPolynomial
from ternary_waring.solver import (
    candidate_chart_values,
    candidate_p_values,
    solve_known_rank,
    solve_unknown_rank,
    solve_waring,
    WaringResult,
)


# ---- Existing known-rank tests ----


def test_solve_known_rank_quartic() -> None:
    """End-to-end decomposition of the standard rank-3 quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    result = solve_known_rank(poly, rank=3, p=2)

    assert isinstance(result, WaringResult)
    assert result.rank == 3
    assert result.p == 2
    assert result.chart == "x"

    points_set = {(round(y, 6), round(z, 6)) for y, z in result.affine_points}
    expected_points = {(-1.0, 1.0), (2.0, 1.0), (1.0, 2.0)}
    assert points_set == expected_points

    weights_set = {round(w.real, 6) for w in result.weights}
    assert weights_set == {1.0, 2.0, 3.0}

    assert len(result.quotient_basis) == 3
    assert (0, 0) in result.quotient_basis
    assert result.My.shape == (3, 3)
    assert result.Mz.shape == (3, 3)
    assert isinstance(result.reconstructed, TernaryHomogeneousPolynomial)
    assert result.reconstructed.degree == 4
    assert result.residual < 1e-10

    v_orig = np.asarray(poly.ordinary_vector())
    v_recon = np.asarray(result.reconstructed.ordinary_vector())
    assert np.allclose(v_orig, v_recon, atol=1e-10)


def test_solve_known_rank_wrong_rank_raises() -> None:
    """Wrong rank should raise an error somewhere in the pipeline."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    with pytest.raises(ValueError):
        solve_known_rank(poly, rank=2, p=2)


def test_solve_known_rank_invalid_chart_raises() -> None:
    """Invalid chart name raises ValueError."""
    poly = generate_waring_polynomial(
        3, weights=[1], factors=[(1, 2, 3)],
    )
    with pytest.raises(ValueError, match="chart must be one of"):
        solve_known_rank(poly, rank=1, p=1, chart="w")


# ---- Existing unknown-rank tests ----


def test_solve_unknown_rank_quartic() -> None:
    """Unknown-rank solver finds rank 3 for the standard quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    result = solve_unknown_rank(poly, p=2)

    assert result.rank == 3
    assert result.residual < 1e-10
    assert len(result.affine_points) == 3
    assert result.chart == "x"


def test_solve_unknown_rank_rank_1_quartic() -> None:
    """Unknown-rank solver finds rank 1 for a pure power."""
    poly = generate_waring_polynomial(
        4,
        weights=[1],
        factors=[(1, 2, 3)],
    )

    result = solve_unknown_rank(poly, p=1)

    assert result.rank == 1
    assert result.residual < 1e-10
    assert len(result.affine_points) == 1


# ---- Phase 11B-2: candidate_p_values ----


def test_candidate_p_values_degree_4() -> None:
    assert candidate_p_values(4) == [2, 1, 3]


def test_candidate_p_values_degree_5() -> None:
    assert candidate_p_values(5) == [2, 3, 1, 4]


def test_candidate_p_values_degree_2() -> None:
    assert candidate_p_values(2) == [1]


def test_candidate_p_values_degree_1_raises() -> None:
    with pytest.raises(ValueError):
        candidate_p_values(1)


# ---- Phase 11C: candidate_chart_values ----


def test_candidate_chart_values() -> None:
    assert candidate_chart_values() == ("x", "y", "z")


# ---- Phase 11B-2: solve_waring (existing) ----


def test_solve_waring_rank_3_quartic() -> None:
    """One-click solver finds rank 3 for the standard quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    result = solve_waring(poly)

    assert result.rank == 3
    assert result.p in {1, 2, 3}
    assert result.chart == "x"
    assert result.residual < 1e-10

    points_set = {(round(y, 6), round(z, 6)) for y, z in result.affine_points}
    assert points_set == {(-1.0, 1.0), (2.0, 1.0), (1.0, 2.0)}

    weights_set = {round(w.real, 6) for w in result.weights}
    assert weights_set == {1.0, 2.0, 3.0}


def test_solve_waring_rank_1_quartic() -> None:
    """One-click solver finds rank 1 for a pure power."""
    poly = generate_waring_polynomial(
        4,
        weights=[5],
        factors=[(1, 2, 3)],
    )

    result = solve_waring(poly)

    assert result.rank == 1
    assert result.chart == "x"
    assert result.residual < 1e-10

    points_set = {(round(y, 6), round(z, 6)) for y, z in result.affine_points}
    assert points_set == {(2.0, 3.0)}

    weights_set = {round(w.real, 6) for w in result.weights}
    assert weights_set == {5.0}


def test_solve_waring_rank_2_quartic() -> None:
    """One-click solver finds rank 2 for a 2-term quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[2, -3],
        factors=[(1, -1, 2), (1, 3, -1)],
    )

    result = solve_waring(poly)

    assert result.rank == 2
    assert result.chart == "x"
    assert result.residual < 1e-10

    points_set = {(round(y, 6), round(z, 6)) for y, z in result.affine_points}
    assert points_set == {(-1.0, 2.0), (3.0, -1.0)}

    weights_set = {round(w.real, 6) for w in result.weights}
    assert weights_set == {2.0, -3.0}


def test_solve_waring_p_fallback() -> None:
    """Solver tries multiple p values if some fail."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    result = solve_waring(poly, p_candidates=[1, 2, 3])

    assert result.rank == 3
    assert result.chart == "x"
    assert result.residual < 1e-10


# ---- Phase 11C: x-chart unavailable ----


def test_solve_waring_x_unavailable_falls_back() -> None:
    """When x-chart fails (x-coefficient is 0), fall back to y-chart."""
    # f = 5*(0*x + 1*y + 2*z)^4 = 5*(y + 2z)^4
    # x-chart: factor (0, 1, 2) -> x=1 would give infinite coordinates -> fails
    # y-chart: factor (0, 1, 2) -> y=1 gives (x=0, z=2) -> point (0, 2)
    poly = generate_waring_polynomial(4, [5], [(0, 1, 2)])

    # Explicit x-chart should fail.
    with pytest.raises((ValueError, RuntimeError)):
        solve_waring(poly, chart="x")

    # Auto chart search should succeed.
    result = solve_waring(poly)

    assert result.rank == 1
    assert result.residual < 1e-10
    # Should prefer y-chart since x fails and y is next in order.
    assert result.chart == "y"

    points_set = {(round(y, 6), round(z, 6)) for y, z in result.affine_points}
    assert points_set == {(0.0, 2.0)}

    weights_set = {round(w.real, 6) for w in result.weights}
    assert weights_set == {5.0}


# ---- Phase 11C: z-chart ----


def test_solve_waring_z_chart_explicit() -> None:
    """Explicit z-chart decomposition of a quartic."""
    # f = 7*(2*x - 3*y + 1*z)^4
    # z-chart: z=1, factor (2, -3, 1), affine point (x=2, y=-3) = (2, -3)
    poly = generate_waring_polynomial(4, [7], [(2, -3, 1)])

    result = solve_waring(poly, chart="z")

    assert result.chart == "z"
    assert result.rank == 1
    assert result.residual < 1e-10

    points_set = {(round(y, 6), round(z, 6)) for y, z in result.affine_points}
    assert points_set == {(2.0, -3.0)}

    weights_set = {round(w.real, 6) for w in result.weights}
    assert weights_set == {7.0}
