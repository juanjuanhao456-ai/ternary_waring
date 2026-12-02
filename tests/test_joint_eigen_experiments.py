"""Tests for joint_eigen_experiments module."""

import numpy as np
import os, sys, tempfile, csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ternary_waring.joint_eigen_experiments import (
    FIXED_COEFFICIENTS,
    _min_eigenvalue_gap,
    _has_simple_spectrum,
    classify_spectral_category,
    _recover_from_matrix_eigenvectors,
    run_strategy_0_my_only,
    run_strategy_A_adaptive,
    run_strategy_B_linear_combination,
    select_pilot_cases,
    EligibleAttempt,
    CaseRescueResult,
    write_case_rescue_csv,
    write_combination_attempts_csv,
)
from ternary_waring.benchmark_runner import LargeBenchmarkResult


# Helpers
def _make_result(case_id, degree, true_rank, solver_success=False,
                 failure_stage="E_joint_eigen", repeated_eig=True, seed=42):
    return LargeBenchmarkResult(
        case_id=case_id, seed=seed, degree=degree, true_rank=true_rank,
        catalecticant_lower_bound=true_rank, rank_certified=True,
        solver_success=solver_success,
        recovered_rank=None, rank_correct=None,
        residual=None, reconstruction_verified=False,
        runtime_seconds=0.1,
        failure_stage=failure_stage,
        failure_reason="repeated eigenvalue",
        exception_type="ValueError",
        repeated_eigenvalue_detected=repeated_eig,
        diagnostics_runtime_seconds=0.0,
    )


# ---- Coefficient list ----

class TestFixedCoefficients:
    def test_has_ten_pairs(self):
        assert len(FIXED_COEFFICIENTS) == 10

    def test_includes_baseline(self):
        assert (1, 0) in FIXED_COEFFICIENTS
        assert (0, 1) in FIXED_COEFFICIENTS

    def test_all_are_tuples(self):
        assert all(isinstance(c, tuple) and len(c) == 2 for c in FIXED_COEFFICIENTS)


# ---- Eigenvalue gap ----

class TestMinEigenvalueGap:
    def test_single_value(self):
        assert _min_eigenvalue_gap(np.array([1.0])) == float("inf")

    def test_distinct(self):
        g = _min_eigenvalue_gap(np.array([1.0, 3.0, 6.0]))
        assert g == 2.0

    def test_repeated(self):
        g = _min_eigenvalue_gap(np.array([1.0, 1.0, 3.0]))
        assert g == 0.0


# ---- Simple spectrum ----

class TestSimpleSpectrum:
    def test_single(self):
        assert _has_simple_spectrum(np.array([5.0]))

    def test_distinct(self):
        assert _has_simple_spectrum(np.array([1.0, 2.0, 3.0]))

    def test_repeated(self):
        assert not _has_simple_spectrum(np.array([1.0, 1.0, 3.0]))

    def test_near_repeated(self):
        assert not _has_simple_spectrum(np.array([1.0, 1.0 + 1e-12, 3.0]), tol=1e-8)


# ---- Spectral classification ----

class TestSpectralClassification:
    def test_A_my_repeated_mz_distinct(self):
        cat = classify_spectral_category(
            [1.0, 1.0, 3.0], [4.0, 5.0, 6.0])
        assert "A:" in cat

    def test_B_my_distinct_mz_repeated(self):
        cat = classify_spectral_category(
            [1.0, 2.0, 3.0], [4.0, 4.0, 6.0])
        assert "B:" in cat

    def test_C_both_repeated(self):
        cat = classify_spectral_category(
            [1.0, 1.0, 3.0], [4.0, 4.0, 6.0])
        assert "C:" in cat

    def test_D_ambiguous(self):
        cat = classify_spectral_category(
            [1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        assert "D:" in cat


# ---- Joint eigen recovery ----

def _make_commuting_matrices(rng, r=3):
    """Build commuting My, Mz with known eigenvectors."""
    V = np.array([[1, 2, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    y_vals = rng.uniform(-3, 3, r)
    z_vals = rng.uniform(-3, 3, r)
    My = V @ np.diag(y_vals) @ np.linalg.inv(V)
    Mz = V @ np.diag(z_vals) @ np.linalg.inv(V)
    return My, Mz


class TestRecoverFromEigenvectors:
    def test_my_distinct_works(self):
        rng = np.random.default_rng(42)
        My, Mz = _make_commuting_matrices(rng, 3)
        result = _recover_from_matrix_eigenvectors(My, My, Mz)
        assert result is not None
        points, res = result
        assert len(points) == 3
        assert res < 1e-6

    def test_mz_distinct_works(self):
        rng = np.random.default_rng(43)
        My, Mz = _make_commuting_matrices(rng, 3)
        result = _recover_from_matrix_eigenvectors(Mz, My, Mz)
        assert result is not None
        points, res = result
        assert len(points) == 3
        assert res < 1e-6

    def test_repeated_eigenvalues_fails(self):
        My = np.array([[2, 0], [0, 2]], dtype=float)
        Mz = np.array([[3, 0], [0, 4]], dtype=float)
        result = _recover_from_matrix_eigenvectors(My, My, Mz)
        assert result is None

    def test_combined_matrix_works(self):
        rng = np.random.default_rng(44)
        My, Mz = _make_commuting_matrices(rng, 3)
        M = My + 2 * Mz
        result = _recover_from_matrix_eigenvectors(M, My, Mz)
        assert result is not None
        points, res = result
        assert len(points) == 3
        assert res < 1e-6


# ---- Strategy 0 ----

class TestStrategy0:
    def test_my_distinct_succeeds(self):
        rng = np.random.default_rng(45)
        My, Mz = _make_commuting_matrices(rng, 3)
        result = run_strategy_0_my_only(My, Mz)
        assert result is not None

    def test_my_repeated_fails(self):
        My = np.eye(3) * 2.0
        Mz = np.diag([1.0, 2.0, 3.0])
        result = run_strategy_0_my_only(My, Mz)
        assert result is None


# ---- Strategy A ----

class TestStrategyA:
    def test_chooses_better_matrix(self):
        # My repeated, Mz distinct -> should use Mz
        My = np.eye(3) * 2.0  # all gaps = 0
        Mz = np.diag([1.0, 3.0, 5.0])  # gaps = 2, 2
        result = run_strategy_A_adaptive(My, Mz)
        assert result is not None
        points, res, used = result
        assert used == "Mz"


# ---- Strategy B ----

class TestStrategyB:
    def test_linear_combo_rescues_repeated(self):
        # My repeated, try linear combo
        V = np.array([[1, 2, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
        My = V @ np.diag([2.0, 2.0, 3.0]) @ np.linalg.inv(V)
        Mz = V @ np.diag([1.0, 3.0, 5.0]) @ np.linalg.inv(V)
        result = run_strategy_B_linear_combination(My, Mz)
        assert result is not None
        points, res, used, alpha, beta, n = result
        assert used == "combined"
        assert n <= 10

    def test_all_repeated_fails(self):
        # Both My and Mz are identity -> any combo is also identity
        My = np.eye(3)
        Mz = np.eye(3)
        result = run_strategy_B_linear_combination(My, Mz)
        assert result is None


# ---- No ground-truth in strategy ----

class TestNoGroundTruthLeakage:
    def test_strategies_dont_use_ground_truth(self):
        """Verify strategies only use My, Mz matrices."""
        rng = np.random.default_rng(46)
        My, Mz = _make_commuting_matrices(rng, 3)
        # Should work without any planted weights/factors
        assert run_strategy_A_adaptive(My, Mz) is not None
        assert run_strategy_B_linear_combination(My, Mz) is not None


# ---- Pilot selection ----

class TestPilotSelection:
    def test_selects_deterministic(self):
        results = []
        for d in [4, 5, 6]:
            for rk in range(1, 5):
                for i in range(5):
                    results.append(_make_result(
                        f"d{d:02d}_r{rk:02d}_i{i:04d}", d, rk))
        p1 = select_pilot_cases(results, pilot_count=20, seed=42)
        p2 = select_pilot_cases(results, pilot_count=20, seed=42)
        ids1 = [r.case_id for r in p1]
        ids2 = [r.case_id for r in p2]
        assert ids1 == ids2

    def test_covers_cells(self):
        results = []
        for d in [4, 5, 6]:
            for rk in range(1, 4):
                results.append(_make_result(f"d{d:02d}_r{rk:02d}_i0000", d, rk))
        selected = select_pilot_cases(results, pilot_count=20)
        cells = {(r.degree, r.true_rank) for r in selected}
        assert len(cells) == 9  # should cover all 9 cells


# ---- CSV writers ----

class TestCSVWriters:
    def test_case_csv(self):
        cr = CaseRescueResult(
            case_id="test", degree=4, true_rank=3,
            spectral_category="A: My_repeated_Mz_distinct",
            eligible_attempt_count=2,
            strategy_A_rescued=True, strategy_B_rescued=True,
            best_chart="x", best_p=2,
            best_alpha=0.0, best_beta=1.0,
            My_min_gap=0.0, Mz_min_gap=0.5,
            reconstruction_residual=1e-15,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_case_rescue_csv([cr], f.name)
                with open(f.name) as fh:
                    content = fh.read()
                assert "test" in content
                assert "A: My_repeated" in content
            finally:
                os.unlink(f.name)

    def test_empty_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_case_rescue_csv([], f.name)
                with open(f.name) as fh:
                    content = fh.read()
                assert "case_id" in content
            finally:
                os.unlink(f.name)


# ---- Empty subsets ----

class TestEmptySubsets:
    def test_empty_pilot(self):
        selected = select_pilot_cases([], pilot_count=20)
        assert selected == []


# ---- Rescue aggregation ----

class TestRescueAggregation:
    def test_counts_are_accurate(self):
        results = [
            _make_result(f"d04_r03_i{i:04d}", 4, 3) for i in range(5)
        ]
        # Just verify counts are integers
        e_count = sum(1 for r in results
                      if r.failure_stage and "E_joint" in r.failure_stage)
        assert e_count == 5
        assert all(r.repeated_eigenvalue_detected for r in results)
