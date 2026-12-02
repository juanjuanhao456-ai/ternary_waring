import numpy as np
import pytest

from ternary_waring import (
    apolar_relations,
    dehomogenize_relations,
    generate_waring_polynomial,
    multiplication_matrices,
    quotient_basis,
)


def test_quotient_basis_rank_3_quartic() -> None:
    """Quotient basis for a rank-3 quartic synthetic polynomial."""
    # f = (x+y+2z)^4 + 2*(x+2y+z)^4 + 3*(x-y+z)^4, rank = 3
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    # With degree-4 homogeneous polynomial and p=2 (dim S_2 = 6 > rank 3),
    # the Catalecticant left kernel yields 3 degree-2 apolar relations.
    relations, _ = apolar_relations(poly, 2)
    assert len(relations) == 3

    # Dehomogenize to the x = 1 affine chart.
    affine_relations = dehomogenize_relations(relations, chart="x")
    assert len(affine_relations) == 3

    # Compute the quotient-algebra basis.
    basis = quotient_basis(affine_relations, 3)

    assert len(basis) == 3
    assert (0, 0) in basis

    # Sorted by increasing total degree.
    for i in range(len(basis) - 1):
        j1, k1 = basis[i]
        j2, k2 = basis[i + 1]
        assert j1 + k1 <= j2 + k2


def test_quotient_basis_rank_mismatch_raises() -> None:
    """Providing a wrong rank raises a ValueError."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")

    with pytest.raises(ValueError, match="dimension"):
        quotient_basis(affine_relations, 2)


def test_empty_relations_raises() -> None:
    with pytest.raises(ValueError, match="no non-zero relations"):
        quotient_basis([], 3)


def test_rank_zero_or_negative_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        quotient_basis([{(0, 0): 1.0}], 0)


def test_ideal_contains_one_raises() -> None:
    """If 1 is in the ideal (quotient dimension 0), raise an error."""
    with pytest.raises(ValueError, match="ideal may contain 1"):
        quotient_basis([{(0, 0): 1.0}], 1)


# ---- Phase 6B-2: multiplication matrices ----


def test_multiplication_matrices_rank_3_quartic() -> None:
    """Multiplication matrices for the rank-3 quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")
    basis = quotient_basis(affine_relations, 3)

    My, Mz = multiplication_matrices(affine_relations, basis)

    assert My.shape == (3, 3)
    assert Mz.shape == (3, 3)

    # Commuting matrices.
    commutator = My @ Mz - Mz @ My
    assert np.linalg.norm(commutator) < 1e-8

    # Eigenvalues of My: approximately -1, 1, 2.
    eig_y = np.sort(np.linalg.eigvals(My))
    assert eig_y[0] == pytest.approx(-1, abs=1e-8)
    assert eig_y[1] == pytest.approx(1, abs=1e-8)
    assert eig_y[2] == pytest.approx(2, abs=1e-8)

    # Eigenvalues of Mz: approximately 1, 1, 2.
    eig_z = np.sort(np.linalg.eigvals(Mz))
    assert eig_z[0] == pytest.approx(1, abs=1e-8)
    assert eig_z[1] == pytest.approx(1, abs=1e-8)
    assert eig_z[2] == pytest.approx(2, abs=1e-8)


def test_multiplication_matrices_basis_contains_one() -> None:
    """The first basis element is 1; verify y*1 and z*1 columns."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")
    basis = quotient_basis(affine_relations, 3)

    # basis should be [(0,0), (1,0), (0,1)]
    assert basis == [(0, 0), (1, 0), (0, 1)]

    My, Mz = multiplication_matrices(affine_relations, basis)

    # y * 1 = y => column 0 of My should be [0, 1, 0]^T
    assert My[0, 0] == pytest.approx(0, abs=1e-10)
    assert My[1, 0] == pytest.approx(1, abs=1e-10)
    assert My[2, 0] == pytest.approx(0, abs=1e-10)

    # z * 1 = z => column 0 of Mz should be [0, 0, 1]^T
    assert Mz[0, 0] == pytest.approx(0, abs=1e-10)
    assert Mz[1, 0] == pytest.approx(0, abs=1e-10)
    assert Mz[2, 0] == pytest.approx(1, abs=1e-10)


def test_multiplication_matrices_remainder_not_in_basis_raises() -> None:
    """Using an incomplete basis raises a ValueError."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    relations, _ = apolar_relations(poly, 2)
    affine_relations = dehomogenize_relations(relations, chart="x")

    # Basis missing a needed monomial, e.g. only {(0,0), (1,0)}.
    bad_basis = [(0, 0), (1, 0)]

    with pytest.raises(ValueError, match="not in the basis"):
        multiplication_matrices(affine_relations, bad_basis)
