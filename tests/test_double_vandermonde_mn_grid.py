"""Diagnostic grid over known Double Vandermonde node counts."""

import numpy as np

from ternary_waring.double_vandermonde_sparse import (
    solve_double_vandermonde_polynomial_auto_init,
)
from ternary_waring.synthetic import generate_waring_polynomial


NODE_GRIDS = (
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
)


def test_mn_grid_diagnostic(capsys) -> None:
    """Record fixed-seed behavior without defining an automatic selector."""
    poly = generate_waring_polynomial(
        3,
        weights=[1, 2],
        factors=[(1, 0, 0), (1, 1, 2)],
    )
    records = []

    for m, n in NODE_GRIDS:
        result = solve_double_vandermonde_polynomial_auto_init(
            poly,
            m=m,
            n=n,
            n_starts=8,
            seed=2026,
            residual_tol=1e-8,
        )
        record = {
            "m": m,
            "n": n,
            "candidates": m * n,
            "success": result.success,
            "nnz": result.nnz,
            "moment_residual": result.residual_norm,
            "polynomial_residual": result.polynomial_residual,
            "best_initialization_index": result.best_initialization_index,
        }
        records.append(record)

        assert result.Gamma.shape == (m, n)
        assert result.nnz == len(result.support)
        assert 1 <= result.nnz <= m * n
        assert np.isfinite(result.residual_norm)
        assert result.polynomial_residual is not None
        assert np.isfinite(result.polynomial_residual)
        assert result.best_initialization_index is not None
        assert 0 <= result.best_initialization_index < 8
        assert len(result.history) == 8

    assert len(records) == len(NODE_GRIDS)

    with capsys.disabled():
        print(
            "m n candidates success nnz moment_residual "
            "polynomial_residual best_initialization_index"
        )
        for record in records:
            print(
                record["m"],
                record["n"],
                record["candidates"],
                record["success"],
                record["nnz"],
                f'{record["moment_residual"]:.12e}',
                f'{record["polynomial_residual"]:.12e}',
                record["best_initialization_index"],
            )
