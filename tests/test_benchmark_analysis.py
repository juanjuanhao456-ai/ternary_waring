"""Tests for CSV export, round-trip, and offline analysis."""

import os
import tempfile

import numpy as np
import pytest

from ternary_waring.benchmark_generators import generate_synthetic_case, generate_synthetic_cases
from ternary_waring.benchmark_runner import (
    LargeBenchmarkResult,
    analyze_benchmark_results,
    read_benchmark_results_csv,
    run_synthetic_benchmark,
    write_analysis_summary_csv,
    write_benchmark_results_csv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_success_result() -> LargeBenchmarkResult:
    """A manually constructed success record for controlled tests."""
    return LargeBenchmarkResult(
        case_id="d04_r03_i0000",
        seed=12345678,
        degree=4,
        true_rank=3,
        catalecticant_lower_bound=3,
        rank_certified=True,
        solver_success=True,
        recovered_rank=3,
        rank_correct=True,
        selected_p=2,
        selected_chart="x",
        residual=5.2e-16,
        reconstruction_verified=True,
        runtime_seconds=0.042,
        quotient_basis_dimension=3,
        multiplication_matrix_dimension=3,
    )


def _make_failure_result() -> LargeBenchmarkResult:
    """A manually constructed failure record."""
    return LargeBenchmarkResult(
        case_id="d05_r02_i0001",
        seed=87654321,
        degree=5,
        true_rank=2,
        catalecticant_lower_bound=2,
        rank_certified=True,
        solver_success=False,
        recovered_rank=None,
        rank_correct=None,
        selected_p=None,
        selected_chart=None,
        residual=None,
        reconstruction_verified=False,
        runtime_seconds=0.031,
        quotient_basis_dimension=None,
        multiplication_matrix_dimension=None,
        failure_stage="C_quotient_basis",
        failure_reason="No verified Waring decomposition found.",
        exception_type="RuntimeError",
        repeated_eigenvalue_detected=False,
        diagnostics_runtime_seconds=0.015,
    )


# ---------------------------------------------------------------------------
# CSV round-trip
# ---------------------------------------------------------------------------

def test_csv_round_trip_success() -> None:
    r1 = _make_success_result()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        tmp = f.name
    try:
        write_benchmark_results_csv([r1], tmp)
        recovered = read_benchmark_results_csv(tmp)
        assert len(recovered) == 1
        r2 = recovered[0]

        assert r2.case_id == r1.case_id
        assert r2.seed == r1.seed
        assert r2.degree == r1.degree
        assert r2.true_rank == r1.true_rank
        assert r2.rank_certified == r1.rank_certified
        assert r2.solver_success == r1.solver_success
        assert r2.recovered_rank == r1.recovered_rank
        assert r2.rank_correct is True
        assert r2.selected_p == r1.selected_p
        assert r2.selected_chart == r1.selected_chart
        assert r2.residual == pytest.approx(r1.residual)
        assert r2.reconstruction_verified == r1.reconstruction_verified
        assert r2.runtime_seconds == pytest.approx(r1.runtime_seconds)
        assert r2.quotient_basis_dimension == r1.quotient_basis_dimension
        assert r2.multiplication_matrix_dimension == r1.multiplication_matrix_dimension
        assert r2.failure_stage is None
        assert r2.failure_reason is None
        assert r2.exception_type is None
    finally:
        os.unlink(tmp)


def test_csv_round_trip_failure() -> None:
    r1 = _make_failure_result()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        tmp = f.name
    try:
        write_benchmark_results_csv([r1], tmp)
        recovered = read_benchmark_results_csv(tmp)
        assert len(recovered) == 1
        r2 = recovered[0]

        assert r2.solver_success is False
        assert r2.recovered_rank is None
        assert r2.rank_correct is None
        assert r2.selected_p is None
        assert r2.selected_chart is None
        assert r2.residual is None
        assert r2.quotient_basis_dimension is None
        assert r2.multiplication_matrix_dimension is None
        assert r2.failure_stage == "C_quotient_basis"
        assert r2.failure_reason == "No verified Waring decomposition found."
        assert r2.exception_type == "RuntimeError"
        assert r2.repeated_eigenvalue_detected is False
    finally:
        os.unlink(tmp)


def test_csv_quotes_and_commas() -> None:
    r1 = _make_success_result()
    r1.failure_reason = 'Error: "x", "y", and "z" charts failed.  See log.'
    r1.exception_type = "RuntimeError"
    r1.solver_success = False
    r1.failure_stage = "E_joint_eigen"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        tmp = f.name
    try:
        write_benchmark_results_csv([r1], tmp)
        recovered = read_benchmark_results_csv(tmp)
        r2 = recovered[0]
        assert r2.failure_reason == r1.failure_reason
        assert r2.exception_type == "RuntimeError"
    finally:
        os.unlink(tmp)


# ---------------------------------------------------------------------------
# Analysis -- overall
# ---------------------------------------------------------------------------

def test_analysis_overall() -> None:
    r1 = _make_success_result()
    r2 = _make_failure_result()
    analysis = analyze_benchmark_results([r1, r2])

    ov = analysis["overall"]
    assert ov["total_cases"] == 2
    assert ov["certified_cases"] == 2
    assert ov["solver_successes"] == 1
    assert ov["solver_failures"] == 1
    assert ov["solver_success_rate"] == 0.5
    assert ov["rank_correct_count"] == 1
    assert ov["rank_accuracy_among_successes"] == 1.0
    assert ov["reconstruction_verified_count"] == 1
    assert ov["mean_runtime_seconds"] is not None


def test_analysis_certified_uncertified() -> None:
    r1 = _make_success_result()
    r1.rank_certified = True
    r2 = _make_success_result()
    r2.rank_certified = False
    r2.case_id = "d05_r02_i0000"
    r2.degree = 5

    analysis = analyze_benchmark_results([r1, r2])
    cert = analysis["certified"]
    uncert = analysis["uncertified"]

    assert cert["N"] == 1
    assert cert["solver_success_rate"] == 1.0
    assert uncert["N"] == 1
    assert uncert["solver_success_rate"] == 1.0


def test_analysis_by_degree() -> None:
    results = []
    for d in [3, 4, 5]:
        for i in range(2):
            r = _make_success_result()
            r.case_id = f"d{d:02d}_r03_i{i:04d}"
            r.degree = d
            results.append(r)
    # Make one failure in degree 4.
    results[3].solver_success = False

    analysis = analyze_benchmark_results(results)
    by_deg = analysis["by_degree"]
    assert by_deg[3]["N"] == 2
    assert by_deg[3]["success"] == 2
    assert by_deg[4]["N"] == 2
    assert by_deg[4]["success"] == 1
    assert by_deg[4]["failure"] == 1
    assert by_deg[5]["success"] == 2


def test_analysis_by_degree_rank() -> None:
    r1 = _make_success_result()
    r2 = _make_success_result()
    r2.case_id = "d04_r02_i0000"
    r2.true_rank = 2

    analysis = analyze_benchmark_results([r1, r2])
    by_dr = analysis["by_degree_rank"]
    assert "(4,2)" in by_dr
    assert "(4,3)" in by_dr


def test_failure_taxonomy() -> None:
    r1 = _make_failure_result()
    r2 = _make_failure_result()
    r2.case_id = "d05_r02_i0002"
    r2.failure_stage = "E_joint_eigen"
    r2.repeated_eigenvalue_detected = True

    results = [_make_success_result(), r1, r2]
    analysis = analyze_benchmark_results(results)
    ft = analysis["failure_taxonomy"]

    assert ft["total_failures"] == 2
    assert ft["counts"].get("C_quotient_basis") == 1
    assert ft["counts"].get("E_joint_eigen") == 1
    assert ft["percentages"]["C_quotient_basis"] == 0.5
    assert ft["percentages"]["E_joint_eigen"] == 0.5


def test_empty_results() -> None:
    analysis = analyze_benchmark_results([])
    assert analysis["total"] == 0


def test_all_failures() -> None:
    r1 = _make_failure_result()
    r2 = _make_failure_result()
    r2.case_id = "d05_r02_i0002"

    analysis = analyze_benchmark_results([r1, r2])
    ov = analysis["overall"]
    assert ov["solver_successes"] == 0
    assert ov["solver_failures"] == 2
    assert ov["rank_accuracy_among_successes"] is None  # 0/0
    assert ov["mean_residual"] is None
    assert ov["median_residual"] is None


# ---------------------------------------------------------------------------
# Summary CSV export
# ---------------------------------------------------------------------------

def test_write_analysis_summary_csv() -> None:
    r1 = _make_success_result()
    r2 = _make_failure_result()
    analysis = analyze_benchmark_results([r1, r2])

    with tempfile.TemporaryDirectory() as tmpdir:
        paths = write_analysis_summary_csv(analysis, tmpdir)
        assert os.path.isfile(paths["overall"])
        assert os.path.isfile(paths["by_degree"])
        assert os.path.isfile(paths["by_degree_rank"])
        assert os.path.isfile(paths["failure_taxonomy"])

