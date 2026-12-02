"""Diagnostics relating Double Vandermonde grid shape to sparse support."""

import numpy as np

from ternary_waring.double_vandermonde_sparse import (
    solve_double_vandermonde_polynomial_auto_init,
)
from ternary_waring.synthetic import generate_waring_polynomial


STRUCTURE_CASES = (
    (
        "shared_b",
        [(0, 0), (0, 2)],
        [1, 2],
        ((1, 1), (1, 2), (2, 1), (2, 2)),
    ),
    (
        "shared_c",
        [(0, 0), (1, 0)],
        [1, 2],
        ((1, 1), (1, 2), (2, 1), (2, 2)),
    ),
    (
        "l_shape",
        [(0, 0), (0, 2), (1, 2)],
        [1, 2, 3],
        ((1, 2), (2, 1), (2, 2), (2, 3)),
    ),
    (
        "fully_distinct",
        [(0, 0), (1, 2), (-1, 1)],
        [1, 2, 3],
        ((2, 2), (2, 3), (3, 2), (3, 3)),
    ),
)


def test_mn_structure_diagnostic(capsys) -> None:
    """Record actual fixed-seed outcomes without enforcing expected minima."""
    records = []

    for case, points, weights, grids in STRUCTURE_CASES:
        factors = [(1, b, c) for b, c in points]
        poly = generate_waring_polynomial(3, weights=weights, factors=factors)

        for m, n in grids:
            result = solve_double_vandermonde_polynomial_auto_init(
                poly,
                m=m,
                n=n,
                n_starts=8,
                seed=2026,
                residual_tol=1e-8,
            )
            records.append(
                {
                    "case": case,
                    "m": m,
                    "n": n,
                    "success": result.success,
                    "nnz": result.nnz,
                    "moment_residual": result.residual_norm,
                    "polynomial_residual": result.polynomial_residual,
                }
            )

            assert result.Gamma.shape == (m, n)
            assert result.nnz == len(result.support)
            assert 1 <= result.nnz <= m * n
            assert np.isfinite(result.residual_norm)
            assert result.polynomial_residual is not None
            assert np.isfinite(result.polynomial_residual)
            assert result.best_initialization_index is not None
            assert 0 <= result.best_initialization_index < 8
            assert len(result.history) == 8

    assert len(records) == sum(len(grids) for *_, grids in STRUCTURE_CASES)

    with capsys.disabled():
        print("case m n success nnz moment_residual polynomial_residual")
        for record in records:
            print(
                record["case"],
                record["m"],
                record["n"],
                record["success"],
                record["nnz"],
                f'{record["moment_residual"]:.12e}',
                f'{record["polynomial_residual"]:.12e}',
            )
