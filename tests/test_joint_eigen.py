import numpy as np
import pytest

from ternary_waring import (
    apolar_relations,
    dehomogenize_relations,
    generate_waring_polynomial,
    multiplication_matrices,
    quotient_basis,
)
from ternary_waring.joint_eigen import recover_affine_points


def test_recover_affine_points_rank_3_quartic() -> None:
    """Recover affine points for the standard rank-3 quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")
    basis = quotient_basis(affine_relations, 3)
    My, Mz = multiplication_matrices(affine_relations, basis)

    points = recover_affine_points(My, Mz)

    assert len(points) == 3

    # Expected points (order-independent): (-1, 1), (1, 2), (2, 1)
    expected = {(-1, 1), (1, 2), (2, 1)}
    recovered = set()
    for y, z in points:
        recovered.add((round(y, 8), round(z, 8)))

    assert recovered == expected


def test_joint_eigenpair_residuals() -> None:
    """Verify My v ~ y v and Mz v ~ z v for each recovered point."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")
    basis = quotient_basis(affine_relations, 3)
    My, Mz = multiplication_matrices(affine_relations, basis)

    eigvals, eigvecs = np.linalg.eig(My)

    for col in range(3):
        y = eigvals[col]
        v = eigvecs[:, col]
        z = (v.conj().T @ Mz @ v) / (v.conj().T @ v)

        assert np.linalg.norm(My @ v - y * v) < 1e-8
        assert np.linalg.norm(Mz @ v - z * v) < 1e-8


def test_repeated_eigenvalues_raises() -> None:
    """My with a repeated eigenvalue raises ValueError."""
    My = np.diag([2.0, 2.0, 3.0])
    Mz = np.diag([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="not distinct"):
        recover_affine_points(My, Mz)


def test_non_commuting_raises() -> None:
    """Non-commuting My, Mz raise ValueError."""
    My = np.diag([1.0, 2.0, 3.0])
    Mz = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)

    with pytest.raises(ValueError, match="do not commute"):
        recover_affine_points(My, Mz)
