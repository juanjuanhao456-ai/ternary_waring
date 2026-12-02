"""Tests for fixed-support variable-projection node updates."""

from types import SimpleNamespace

import numpy as np

from ternary_waring.double_vandermonde_sparse import variable_projection
from ternary_waring.double_vandermonde_sparse.moments import moments_from_parameters
from ternary_waring.double_vandermonde_sparse.variable_projection import (
    update_bc_variable_projection,
)
from ternary_waring.double_vandermonde_sparse.vandermonde import (
    build_double_vandermonde_matrix,
    vectorize_gamma,
)


DEGREE = 3
B0 = [0.1, 0.8]
C0 = [0.2, 1.8]
TARGET_GAMMA = np.array([[1, 0], [0, 2]], dtype=float)
TARGET_MOMENTS, _ = moments_from_parameters(
    DEGREE, [0, 1], [0, 2], TARGET_GAMMA
)


def test_matching_diagonal_support_projects_to_zero_residual() -> None:
    result = update_bc_variable_projection(
        DEGREE, B0, C0, [(0, 0), (1, 1)], TARGET_MOMENTS
    )

    assert result.initial_residual_norm > 0
    assert result.final_residual_norm < 1e-8
    assert result.success
    assert result.nfev > 0


def test_matching_off_diagonal_support_projects_to_zero_residual() -> None:
    result = update_bc_variable_projection(
        DEGREE, B0, C0, [(0, 1), (1, 0)], TARGET_MOMENTS
    )

    assert result.final_residual_norm < 1e-8
    assert result.success
    assert np.count_nonzero(result.Gamma) == 2


def test_shared_row_support_has_nonzero_projected_residual() -> None:
    result = update_bc_variable_projection(
        DEGREE, B0, C0, [(0, 0), (0, 1)], TARGET_MOMENTS
    )

    assert result.final_residual_norm > 1e-6
    assert result.final_residual_norm < result.initial_residual_norm


def test_final_projected_gamma_reconstructs_the_reported_residual() -> None:
    support = [(0, 0), (1, 1)]
    result = update_bc_variable_projection(
        DEGREE, B0, C0, support, TARGET_MOMENTS
    )
    matrix, _, columns = build_double_vandermonde_matrix(DEGREE, result.b, result.c)

    reconstructed = matrix @ vectorize_gamma(result.Gamma)
    residual = np.linalg.norm(reconstructed - TARGET_MOMENTS)

    assert residual == result.final_residual_norm
    assert all(result.Gamma[p, q] != 0 for p, q in support)
    assert all(result.Gamma[p, q] == 0 for p, q in columns if (p, q) not in support)


def test_real_optimizer_residual_has_one_entry_per_moment(monkeypatch) -> None:
    support = [(0, 0), (1, 1)]
    captured: dict[str, np.ndarray] = {}

    def capture_optimizer_residual(fun, theta0, *, jac, gtol, max_nfev):
        assert jac == "2-point"
        assert gtol == 1e-8
        captured["residual"] = fun(np.asarray(theta0))
        return SimpleNamespace(
            x=np.asarray(theta0).copy(), nfev=1, success=True
        )

    monkeypatch.setattr(
        variable_projection, "least_squares", capture_optimizer_residual
    )
    result = update_bc_variable_projection(
        DEGREE, B0, C0, support, TARGET_MOMENTS
    )

    matrix, _, _ = build_double_vandermonde_matrix(DEGREE, B0, C0)
    active_columns = [0, 3]
    active_matrix = matrix[:, active_columns]
    active_gamma, _, _, _ = np.linalg.lstsq(
        active_matrix, TARGET_MOMENTS, rcond=None
    )
    projected = active_matrix @ active_gamma - TARGET_MOMENTS

    assert len(captured["residual"]) == len(TARGET_MOMENTS)
    np.testing.assert_allclose(captured["residual"], projected.real)
    np.testing.assert_allclose(
        matrix @ vectorize_gamma(result.Gamma) - TARGET_MOMENTS,
        projected,
    )
    assert result.final_residual_norm == np.linalg.norm(projected)


def test_complex_optimizer_residual_keeps_real_imag_embedding(monkeypatch) -> None:
    support = [(0, 0), (1, 1)]
    captured: dict[str, np.ndarray] = {}

    def capture_optimizer_residual(fun, theta0, *, jac, gtol, max_nfev):
        assert gtol == 1e-8
        captured["residual"] = fun(np.asarray(theta0))
        return SimpleNamespace(
            x=np.asarray(theta0).copy(), nfev=1, success=True
        )

    monkeypatch.setattr(
        variable_projection, "least_squares", capture_optimizer_residual
    )
    zero_imag_moments = TARGET_MOMENTS.astype(np.complex128)
    update_bc_variable_projection(
        DEGREE, B0, C0, support, zero_imag_moments
    )
    assert len(captured["residual"]) == 2 * len(zero_imag_moments)

    complex_moments = zero_imag_moments.copy()
    complex_moments[-1] += 0.25j
    update_bc_variable_projection(
        DEGREE, B0, C0, support, complex_moments
    )

    matrix, _, _ = build_double_vandermonde_matrix(DEGREE, B0, C0)
    active_matrix = matrix[:, [0, 3]]
    active_gamma, _, _, _ = np.linalg.lstsq(
        active_matrix, complex_moments, rcond=None
    )
    projected = active_matrix @ active_gamma - complex_moments
    expected = np.concatenate((projected.real, projected.imag))

    assert len(captured["residual"]) == 2 * len(complex_moments)
    np.testing.assert_allclose(captured["residual"], expected)


def test_real_residual_path_matches_previous_zero_imag_embedding(monkeypatch) -> None:
    support = [(0, 0), (1, 1)]
    fast_result = update_bc_variable_projection(
        DEGREE, B0, C0, support, TARGET_MOMENTS
    )

    def previous_embedding(residual, *, real_problem):
        return np.concatenate((residual.real, residual.imag))

    monkeypatch.setattr(
        variable_projection, "_format_optimizer_residual", previous_embedding
    )
    previous_result = update_bc_variable_projection(
        DEGREE, B0, C0, support, TARGET_MOMENTS
    )

    np.testing.assert_allclose(fast_result.b, previous_result.b, atol=1e-8)
    np.testing.assert_allclose(fast_result.c, previous_result.c, atol=1e-8)
    np.testing.assert_allclose(
        fast_result.Gamma, previous_result.Gamma, atol=1e-8
    )
    np.testing.assert_allclose(
        fast_result.final_residual_norm,
        previous_result.final_residual_norm,
        atol=1e-10,
    )
    assert fast_result.success == previous_result.success
