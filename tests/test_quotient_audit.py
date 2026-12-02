"""Tests for quotient_audit module.

Tests focus on sampling, error extraction, taxonomy building,
chart/p aggregation, and output schemas -- not solver correctness.

Uses small constructed records; does NOT replay real diagnostics.
"""

import csv
import io
import os
import tempfile

import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ternary_waring.quotient_audit import (
    QuotientDiagnosticRecord,
    CaseQuotientSummary,
    _parse_case_index,
    _norm,
    select_stratified_c_failures,
    build_internal_c_taxonomy,
    analyze_chart_p_patterns,
    extract_quotient_dimension_evidence,
    build_mechanism_summary,
    write_attempts_csv,
    write_internal_c_taxonomy_csv,
    write_chart_p_summary_csv,
    write_quotient_dimension_csv,
    write_mechanism_summary_csv,
    write_selected_cases_csv,
    write_mixed_comparison_csv,
    write_f_weights_internal_csv,
    write_factor_descriptors_csv,
)
from ternary_waring.benchmark_runner import LargeBenchmarkResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(case_id, degree, true_rank, solver_success,
                 failure_stage=None, seed=42):
    return LargeBenchmarkResult(
        case_id=case_id, seed=seed, degree=degree, true_rank=true_rank,
        catalecticant_lower_bound=true_rank, rank_certified=True,
        solver_success=solver_success,
        recovered_rank=true_rank if solver_success else None,
        rank_correct=True if solver_success else None,
        selected_p=None, selected_chart=None,
        residual=1e-15 if solver_success else None,
        reconstruction_verified=solver_success,
        runtime_seconds=0.1,
        quotient_basis_dimension=None,
        multiplication_matrix_dimension=None,
        failure_stage=failure_stage,
        failure_reason="err",
        exception_type="RuntimeError",
        repeated_eigenvalue_detected=False,
        diagnostics_runtime_seconds=0.0,
    )


# ---------------------------------------------------------------------------
# Tests: _parse_case_index
# ---------------------------------------------------------------------------

class TestParseCaseIndex:
    def test_standard(self):
        assert _parse_case_index("d04_r03_i0007") == 7

    def test_invalid(self):
        assert _parse_case_index("bad") == 0
        assert _parse_case_index("") == 0


# ---------------------------------------------------------------------------
# Tests: _norm
# ---------------------------------------------------------------------------

class TestNorm:
    def test_none(self):
        assert _norm(None) is None

    def test_replaces_numbers(self):
        result = _norm("rank 5 expected 3")
        assert "5" not in result
        assert "3" not in result
        assert "{n}" in result


# ---------------------------------------------------------------------------
# Tests: stratified sampling
# ---------------------------------------------------------------------------

class TestStratifiedSampling:
    def test_selects_C_failures_only(self):
        results = [
            _make_result("a", 3, 1, True),
            _make_result("b", 3, 2, False, failure_stage="C_quotient_basis"),
            _make_result("c", 4, 1, True),
            _make_result("d", 4, 2, False, failure_stage="E_joint_eigen"),
        ]
        selected = select_stratified_c_failures(results, target_total=60)
        assert len(selected) == 1
        assert selected[0].case_id == "b"

    def test_deterministic(self):
        results = []
        for d in [3, 4]:
            for rk in [1, 2]:
                for i in range(5):
                    results.append(_make_result(
                        f"d{d:02d}_r{rk:02d}_i{i:04d}", d, rk, False,
                        failure_stage="C_quotient_basis"))
        s1 = select_stratified_c_failures(results, sampling_seed=42, target_total=60)
        s2 = select_stratified_c_failures(results, sampling_seed=42, target_total=60)
        ids1 = [r.case_id for r in s1]
        ids2 = [r.case_id for r in s2]
        assert ids1 == ids2

    def test_sorted_output(self):
        results = [
            _make_result("d04_r03_i0005", 4, 3, False, failure_stage="C_quotient_basis"),
            _make_result("d03_r01_i0000", 3, 1, False, failure_stage="C_quotient_basis"),
            _make_result("d04_r03_i0001", 4, 3, False, failure_stage="C_quotient_basis"),
        ]
        selected = select_stratified_c_failures(results, target_total=60)
        assert selected[0].case_id == "d03_r01_i0000"


# ---------------------------------------------------------------------------
# Tests: internal C taxonomy
# ---------------------------------------------------------------------------

class TestInternalCTaxonomy:
    def _make_summary(self, case_id, degree, true_rank, c_errors):
        """c_errors: list of (error_type, error_message) tuples for C failures."""
        attempts = []
        c_ok = 0
        c_fail = 0
        for i, (et, em) in enumerate(c_errors):
            c_fail += 1
            attempts.append(QuotientDiagnosticRecord(
                case_id=case_id, degree=degree, true_rank=true_rank,
                chart="x", p=1, attempted_rank=true_rank + i,
                A_apolar_success=True, B_dehomogenize_success=True,
                C_quotient_basis_success=False,
                C_error_type=et, C_error_message=em,
                C_normalized_message=_norm(em),
            ))
        return CaseQuotientSummary(
            case_id=case_id, degree=degree, true_rank=true_rank,
            total_attempts=len(attempts) + c_ok,
            c_success_attempts=c_ok, c_failure_attempts=c_fail,
            all_charts_fail_at_C=True, all_p_fail_at_C=True,
            attempts=attempts,
        )

    def test_groups_by_normalized_message(self):
        summaries = [
            self._make_summary("a", 3, 2, [
                ("ValueError", "only 2 standard monomials for rank 3"),
            ]),
            self._make_summary("b", 4, 3, [
                ("ValueError", "only 3 standard monomials for rank 4"),
            ]),
            self._make_summary("c", 5, 3, [
                ("ValueError", "matrix rank 2 less than expected rank 3"),
            ]),
        ]
        taxonomy = build_internal_c_taxonomy(summaries)
        # Two distinct normalized patterns
        assert len(taxonomy) == 2

    def test_empty_input(self):
        taxonomy = build_internal_c_taxonomy([])
        assert taxonomy == []


# ---------------------------------------------------------------------------
# Tests: chart/p analysis
# ---------------------------------------------------------------------------

class TestChartPAnalysis:
    def test_counts(self):
        summaries = [
            CaseQuotientSummary(
                case_id="a", degree=3, true_rank=1,
                total_attempts=3, c_success_attempts=0, c_failure_attempts=3,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=1,
                        chart="x", p=1, attempted_rank=1,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="err",
                    ),
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=1,
                        chart="y", p=1, attempted_rank=1,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="err",
                    ),
                ],
            ),
        ]
        patterns = analyze_chart_p_patterns(summaries)
        assert len(patterns["chart_stats"]) == 2  # x, y
        assert patterns["chart_stats"][0]["C_failure"] == 1
        assert patterns["chart_stats"][0]["C_success"] == 0


# ---------------------------------------------------------------------------
# Tests: quotient dimension extraction
# ---------------------------------------------------------------------------

class TestQuotientDimension:
    def test_extracts_matrix_rank(self):
        summaries = [
            CaseQuotientSummary(
                case_id="a", degree=3, true_rank=2,
                total_attempts=1, c_success_attempts=0, c_failure_attempts=1,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=2,
                        chart="x", p=1, attempted_rank=2,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="coefficient matrix rank 1 is less than expected rank 2; the ideal may be too large",
                    ),
                ],
            ),
        ]
        rows = extract_quotient_dimension_evidence(summaries)
        assert len(rows) == 1
        assert rows[0]["expected_quotient_dim"] == 2
        assert rows[0]["observed_quotient_dim"] == 1
        assert rows[0]["dimension_note"] == "matrix_rank_insufficient"

    def test_extracts_std_monomials(self):
        summaries = [
            CaseQuotientSummary(
                case_id="b", degree=4, true_rank=3,
                total_attempts=1, c_success_attempts=0, c_failure_attempts=1,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="b", degree=4, true_rank=3,
                        chart="y", p=2, attempted_rank=3,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="only 2 standard monomial candidates for expected rank 3; the ideal may contain 1",
                    ),
                ],
            ),
        ]
        rows = extract_quotient_dimension_evidence(summaries)
        assert len(rows) == 1
        assert rows[0]["dimension_note"] == "insufficient_standard_monomials"


# ---------------------------------------------------------------------------
# Tests: mechanism summary
# ---------------------------------------------------------------------------

class TestMechanismSummary:
    def test_builds_table(self):
        taxonomy = [
            {"internal_exception_type": "ValueError",
             "internal_message_pattern": "only {n} standard monomial candidates",
             "attempt_count": 10, "pct_of_C_failures": 0.5},
        ]
        summaries = [
            CaseQuotientSummary(
                case_id="a", degree=3, true_rank=2,
                total_attempts=2, c_success_attempts=0, c_failure_attempts=2,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=2,
                        chart="x", p=1, attempted_rank=2,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="only 2 standard monomial candidates for rank 3",
                        C_normalized_message="only {n} standard monomial candidates",
                    ),
                ],
            ),
        ]
        patterns = analyze_chart_p_patterns(summaries)
        rows = build_mechanism_summary(taxonomy, summaries, patterns)
        assert len(rows) == 1
        assert rows[0]["n_sampled_cases"] == 1


# ---------------------------------------------------------------------------
# Tests: CSV writers
# ---------------------------------------------------------------------------

class TestCSVWriters:
    def test_attempts_csv(self):
        summaries = [
            CaseQuotientSummary(
                case_id="a", degree=3, true_rank=1,
                total_attempts=1, c_success_attempts=0, c_failure_attempts=1,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=1,
                        chart="x", p=1, attempted_rank=1,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError", C_error_message="err",
                    ),
                ],
            ),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_attempts_csv(summaries, f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "case_id" in content
                assert "C_error_type" in content
            finally:
                os.unlink(f.name)

    def test_empty_attempts_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_attempts_csv([], f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "case_id" in content
            finally:
                os.unlink(f.name)

    def test_selected_cases_csv(self):
        results = [_make_result("d03_r01_i0000", 3, 1, False,
                                failure_stage="C_quotient_basis")]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_selected_cases_csv(results, f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "d03_r01_i0000" in content
            finally:
                os.unlink(f.name)

    def test_f_weights_csv(self):
        report = {"case_id": "x", "found": True, "f_failure_count": 1,
                  "F_failure_attempts": [
                      {"chart": "z", "p": 4, "rank": 6,
                       "error_type": "ValueError",
                       "error_message": "residual too large"}]}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_f_weights_internal_csv(report, f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "residual too large" in content
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Tests: empty subsets safe
# ---------------------------------------------------------------------------

class TestEmptySubsets:
    def test_empty_taxonomy(self):
        assert build_internal_c_taxonomy([]) == []

    def test_empty_chart_p(self):
        patterns = analyze_chart_p_patterns([])
        assert patterns["chart_stats"] == []
        assert patterns["p_stats"] == []
        assert patterns["degree_rank_stats"] == []

    def test_empty_dimension(self):
        assert extract_quotient_dimension_evidence([]) == []

    def test_empty_mechanism(self):
        patterns = analyze_chart_p_patterns([])
        rows = build_mechanism_summary([], [], patterns)
        assert rows == []


# ---------------------------------------------------------------------------
# Tests: outer vs inner error distinction
# ---------------------------------------------------------------------------

class TestOuterVsInner:
    """Verify that our module correctly distinguishes outer RuntimeError
    from internal StageResult errors."""

    def test_outer_error_not_used_in_taxonomy(self):
        """Internal taxonomy must NOT contain the outer RuntimeError pattern."""
        summaries = [
            CaseQuotientSummary(
                case_id="a", degree=3, true_rank=2,
                total_attempts=1, c_success_attempts=0, c_failure_attempts=1,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=2,
                        chart="x", p=1, attempted_rank=2,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="only 2 standard monomials for rank 3",
                    ),
                ],
            ),
        ]
        taxonomy = build_internal_c_taxonomy(summaries)
        for t in taxonomy:
            assert "No verified Waring decomposition found" not in t["internal_message_pattern"]
            assert "RuntimeError" != t["internal_exception_type"]

    def test_inner_error_is_valuerror(self):
        """All internal C errors from quotient_basis are ValueError per code inspection."""
        summaries = [
            CaseQuotientSummary(
                case_id="a", degree=3, true_rank=2,
                total_attempts=1, c_success_attempts=0, c_failure_attempts=1,
                all_charts_fail_at_C=True, all_p_fail_at_C=True,
                attempts=[
                    QuotientDiagnosticRecord(
                        case_id="a", degree=3, true_rank=2,
                        chart="x", p=1, attempted_rank=2,
                        A_apolar_success=True, B_dehomogenize_success=True,
                        C_quotient_basis_success=False,
                        C_error_type="ValueError",
                        C_error_message="only 2 standard monomials for rank 3",
                    ),
                ],
            ),
        ]
        taxonomy = build_internal_c_taxonomy(summaries)
        assert taxonomy[0]["internal_exception_type"] == "ValueError"
