"""Exact checks for the conditional grid/Catalecticant rank proof.

These test finite instances, not convergence of the numerical solver or
universality of the symbolic theorem. Canonical monomial ordering is shared
with the project; no numerical rank threshold is used in these exact checks.
"""

from itertools import combinations

import pytest
import sympy as sp

from ternary_waring.multi_index import (
    multinomial_coefficient,
    ternary_monomials,
)


def evaluation(degree, b, c):
    """Rows use canonical homogeneous monomials, columns row-major pairs."""
    return sp.Matrix(
        [[sp.sympify(p) ** j * sp.sympify(q) ** k for p in b for q in c]
         for _, j, k in ternary_monomials(degree)]
    )


def catalecticant(degree, split, b, c, coefficients):
    """Build entries directly from normalized moments, independently of factors."""
    points = [(sp.sympify(p), sp.sympify(q)) for p in b for q in c]
    moments = {
        (j, k): sum(w * p ** j * q ** k
                    for w, (p, q) in zip(coefficients, points))
        for _, j, k in ternary_monomials(degree)
    }
    return sp.Matrix(
        [[moments[(alpha[1] + delta[1], alpha[2] + delta[2])]
          for delta in ternary_monomials(degree - split)]
         for alpha in ternary_monomials(split)]
    )


@pytest.mark.parametrize("m,n", [
    (1, 2), (2, 1), (1, 4), (4, 1), (2, 2), (2, 3),
    (3, 2), (3, 3), (3, 4), (4, 3), (4, 4),
])
def test_one_column_deletion_boundary(m, n):
    b = [-2, 0, 1, 4][:m]
    c = [-3, -1, 2, 5][:n]
    matrix = evaluation(m + n - 3, b, c)
    assert matrix.rank() == m * n - 1
    kernel = matrix.nullspace()
    assert len(kernel) == 1 and all(entry != 0 for entry in kernel[0])
    for deleted in range(m * n):
        columns = [j for j in range(m * n) if j != deleted]
        assert matrix[:, columns].rank() == m * n - 1


@pytest.mark.parametrize("m,n", [(1, 3), (2, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize("extra_degree", [0, 1, 2])
def test_exact_factorization_and_sparse_or_dense_rank_bounds(m, n, extra_degree):
    b = [-1, 1, 3][:m]
    c = [-2, 0, 2][:n]
    split = m + n - 3
    degree = 2 * split + extra_degree
    total = m * n
    full_weights = [sp.Integer(j + 1) + sp.I * (-1) ** j for j in range(total)]
    supports = [list(range(total)), list(range(total - 1)), [0],
                sorted({0, total - 1})]
    for support in supports:
        weights = [w if j in support else sp.Integer(0)
                   for j, w in enumerate(full_weights)]
        matrix = catalecticant(degree, split, b, c, weights)
        left = evaluation(split, b, c)
        right = evaluation(degree - split, b, c)
        assert matrix == left * sp.diag(*weights) * right.T
        rank = matrix.rank()
        if len(support) < total:
            assert rank == len(support)
        elif extra_degree == 0:
            assert total - 2 <= rank <= total - 1
        else:
            assert rank == total - 1
        if extra_degree == 2:
            middle = catalecticant(degree, split + 1, b, c, weights)
            assert middle.rank() == len(support)


def test_every_proper_support_of_two_by_two_cubic_grid():
    for size in range(1, 4):
        for support in combinations(range(4), size):
            weights = [sp.Integer(j + 1) if j in support else 0 for j in range(4)]
            assert catalecticant(3, 1, [0, 1], [-1, 2], weights).rank() == size


def test_sparse_certificate_also_holds_with_nonreal_nodes():
    b = [0, 1 + sp.I, 2 - sp.I]
    c = [-sp.I, 2 + sp.I]
    weights = [1, 2 + sp.I, 0, -3, 4 - sp.I, 5]
    matrix = evaluation(2, b, c)
    assert matrix.rank() == 5
    assert all(value != 0 for value in matrix.nullspace()[0])
    cat = catalecticant(4, 2, b, c, weights).applyfunc(sp.expand)
    assert cat == (matrix * sp.diag(*weights) * matrix.T).applyfunc(sp.expand)
    assert cat.rank() == 5


def test_manuscript_example_has_exact_waring_rank_three():
    x, y, z = sp.symbols("x y z")
    polynomial = sp.Poly(
        4*x**3 + 6*x**2*y - 21*x**2*z + 6*x*y**2 - 30*x*y*z
        + 3*x*z**2 + 2*y**3 - 15*y**2*z - 3*y*z**2 - 13*z**3,
        x, y, z,
    )
    expression = 2*(x-z)**3 + 3*(x+y-z)**3 - (x+y+2*z)**3
    assert sp.Poly(expression, x, y, z) == polynomial
    normalized = {
        alpha: polynomial.coeff_monomial(x**alpha[0]*y**alpha[1]*z**alpha[2])
        / multinomial_coefficient(alpha)
        for alpha in ternary_monomials(3)
    }
    matrix = sp.Matrix([
        [normalized[tuple(a + b for a, b in zip(alpha, delta))]
         for delta in ternary_monomials(2)]
        for alpha in ternary_monomials(1)
    ])
    assert matrix == catalecticant(3, 1, [0, 1], [-1, 2], [2, 0, 3, -1])
    assert matrix[:, :3].det() == -54
    assert matrix.rank() == 3


def test_two_term_gap_is_attained_on_a_dense_quadratic_grid():
    x, y, z = sp.symbols("x y z")
    weights = [1, 1, 1, -sp.Rational(1, 3)]
    expression = x**2 + (x+z)**2 + (x+y)**2 - (x+y+z)**2/3
    matrix = catalecticant(2, 1, [0, 1], [0, 1], weights)
    assert sp.hessian(expression, (x, y, z)) / 2 == matrix
    assert matrix.rank() == 2
    # A quadratic form's complex Waring rank equals its matrix rank.
    assert len(weights) - matrix.rank() == 2


def test_one_term_gap_is_attained_on_a_dense_cubic_grid():
    x, z = sp.symbols("x z")
    expression = (x-z)**3 + x**3 + (x+z)**3
    root = sp.sqrt(sp.Rational(2, 3))
    shorter = sp.Rational(3, 2) * ((x+root*z)**3 + (x-root*z)**3)
    assert sp.expand(expression - shorter) == 0
    matrix = catalecticant(3, 1, [0], [-1, 0, 1], [1, 1, 1])
    assert matrix.rank() == 2
    assert 3 - matrix.rank() == 1


def test_a_small_fitting_error_does_not_certify_input_waring_rank():
    epsilon = sp.Rational(1, 10**20)
    # x^2 has rank one, whereas x^2 + epsilon*y^2 has rank two.
    assert sp.diag(1, 0, 0).rank() == 1
    assert sp.diag(1, epsilon, 0).rank() == 2
