import numpy as np
import pytest

from ternary_waring import (
    TernaryHomogeneousPolynomial,
    generate_waring_polynomial,
)
from ternary_waring.weights import (
    affine_point_to_factor,
    decomposition_residual,
    reconstruct_from_affine_points,
    recover_weights,
)


# ---- Existing weight recovery tests ----


def test_recover_weights_rank_3_quartic() -> None:
    """Recover Waring weights for the standard rank-3 quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    from ternary_waring import (
        apolar_relations,
        dehomogenize_relations,
        multiplication_matrices,
        quotient_basis,
    )
    from ternary_waring.joint_eigen import recover_affine_points

    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")
    basis = quotient_basis(affine_relations, 3)
    My, Mz = multiplication_matrices(affine_relations, basis)
    points = recover_affine_points(My, Mz)

    weights = recover_weights(poly, points)

    assert len(weights) == 3
    weight_set = {round(w.real, 6) for w in weights}
    assert weight_set == {1.0, 2.0, 3.0}

    from ternary_waring.multi_index import ternary_monomials

    degree = poly.degree
    monomials = ternary_monomials(degree)
    moments = np.asarray(poly.normalized_vector(), dtype=complex)
    V = np.ones((len(monomials), len(points)), dtype=complex)
    for row, (i, j, k) in enumerate(monomials):
        for col, (y, z) in enumerate(points):
            V[row, col] = y**j * z**k
    predicted = V @ np.asarray(weights)
    residual = np.linalg.norm(predicted - moments)
    assert residual < 1e-8


def test_invalid_chart_raises() -> None:
    """Invalid chart name raises ValueError."""
    poly = generate_waring_polynomial(
        3, weights=[1], factors=[(1, 2, 3)],
    )
    with pytest.raises(ValueError, match="chart must be one of"):
        recover_weights(poly, [(2.0, 3.0)], chart="w")


def test_empty_points_returns_empty() -> None:
    """Empty point list returns empty weights."""
    poly = generate_waring_polynomial(
        3, weights=[1], factors=[(1, 2, 3)],
    )
    assert recover_weights(poly, []) == []


# ---- Phase 9B: reconstruction and residual ----


def test_reconstruct_and_residual_rank_3_quartic() -> None:
    """Full round-trip: reconstruct the quartic and verify."""
    original = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    points = [(-1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]
    weights = [3.0, 2.0, 1.0]

    reconstructed = reconstruct_from_affine_points(4, points, weights)

    assert isinstance(reconstructed, TernaryHomogeneousPolynomial)
    assert reconstructed.degree == 4

    residual = decomposition_residual(original, reconstructed)
    assert residual < 1e-10

    v_orig = np.asarray(original.ordinary_vector())
    v_recon = np.asarray(reconstructed.ordinary_vector())
    assert np.allclose(v_orig, v_recon, atol=1e-10)


def test_reconstruct_length_mismatch_raises() -> None:
    """Mismatched points and weights raises ValueError."""
    with pytest.raises(ValueError, match="must equal"):
        reconstruct_from_affine_points(3, [(1.0, 2.0)], [1.0, 2.0])


def test_decomposition_residual_zero_polynomial() -> None:
    """Residual for zero polynomial is handled safely."""
    zero = TernaryHomogeneousPolynomial.from_ordinary_vector(2, [0.0] * 6)
    assert decomposition_residual(zero, zero) == 0.0


# ---- Phase 11C: affine_point_to_factor ----


def test_affine_point_to_factor_x() -> None:
    assert affine_point_to_factor((2.0, 3.0), "x") == (1.0, 2.0, 3.0)


def test_affine_point_to_factor_y() -> None:
    assert affine_point_to_factor((2.0, 3.0), "y") == (2.0, 1.0, 3.0)


def test_affine_point_to_factor_z() -> None:
    assert affine_point_to_factor((2.0, 3.0), "z") == (2.0, 3.0, 1.0)


def test_affine_point_to_factor_invalid_chart() -> None:
    with pytest.raises(ValueError, match="chart must be one of"):
        affine_point_to_factor((1.0, 2.0), "w")


# ---- Phase 11C: chart round-trip ----


def test_reconstruct_y_chart() -> None:
    """Reconstruction with y-chart matches direct generation."""
    # f = (2*x + y + 3*z)^4 with weight 5
    # In y-chart: y=1, factor is (2, 1, 3), affine point is (x=2, z=3) = (2, 3)
    original = generate_waring_polynomial(4, [5], [(2, 1, 3)])

    reconstructed = reconstruct_from_affine_points(4, [(2.0, 3.0)], [5], chart="y")

    v_orig = np.asarray(original.ordinary_vector())
    v_recon = np.asarray(reconstructed.ordinary_vector())
    assert np.allclose(v_orig, v_recon, atol=1e-10)


def test_reconstruct_z_chart() -> None:
    """Reconstruction with z-chart matches direct generation."""
    # f = (1*x + 4*y + z)^4 with weight 3
    # In z-chart: z=1, factor is (1, 4, 1), affine point is (x=1, y=4) = (1, 4)
    original = generate_waring_polynomial(4, [3], [(1, 4, 1)])

    reconstructed = reconstruct_from_affine_points(4, [(1.0, 4.0)], [3], chart="z")

    v_orig = np.asarray(original.ordinary_vector())
    v_recon = np.asarray(reconstructed.ordinary_vector())
    assert np.allclose(v_orig, v_recon, atol=1e-10)
