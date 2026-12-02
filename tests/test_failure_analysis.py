"""Tests for failure_analysis module.

Tests focus on data integrity, filtering, statistical computation,
and CSV output schemas — not mathematical solver correctness.

Uses small constructed records; does NOT replay real diagnostics.
"""

import csv
import io
import os
import tempfile

import pytest

# Import the module under test.
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ternary_waring.failure_analysis import (
    FailureCharacterizationRecord,
    _normalize_reason,
    _parse_case_index,
    build_failure_dataset,
    c_quotient_basis_message_taxonomy,
    c_failure_concentration,
    characterize_joint_eigen_failures,
    compute_failure_rates_by_dr,
    compute_success_transitions,
    find_repeated_eigenvalue_discrepancy,
    report_f_weights_case,
    write_failure_cases_csv,
    write_failure_rates_csv,
    write_success_transitions_csv,
    write_quotient_basis_message_summary_csv,
    write_joint_eigen_failure_summary_csv,
    write_repeated_eigenvalue_discrepancy_csv,
    write_f_weights_case_report_csv,
    write_case_control_csv,
    load_and_verify_formal,
    freeze_formal_checksums,
    _classify_eigen_spectrum,
)
from ternary_waring.benchmark_runner import LargeBenchmarkResult


# ---------------------------------------------------------------------------
# Constructed test records
# ---------------------------------------------------------------------------

def _make_result(case_id, degree, true_rank, solver_success, failure_stage=None,
                 failure_reason=None, exception_type=None,
                 repeated_eigenvalue_detected=False,
                 rank_certified=True, catalecticant_lower_bound=None,
                 selected_p=None, selected_chart=None,
                 quotient_basis_dimension=None,
                 multiplication_matrix_dimension=None,
                 seed=42, runtime_seconds=0.1,
                 diagnostics_runtime_seconds=0.0):
    """Factory helper for LargeBenchmarkResult."""
    lb = catalecticant_lower_bound if catalecticant_lower_bound is not None else true_rank
    return LargeBenchmarkResult(
        case_id=case_id, seed=seed, degree=degree, true_rank=true_rank,
        catalecticant_lower_bound=lb, rank_certified=rank_certified,
        solver_success=solver_success,
        recovered_rank=true_rank if solver_success else None,
        rank_correct=True if solver_success else None,
        selected_p=selected_p,
        selected_chart=selected_chart,
        residual=1e-15 if solver_success else None,
        reconstruction_verified=solver_success,
        runtime_seconds=runtime_seconds,
        quotient_basis_dimension=quotient_basis_dimension,
        multiplication_matrix_dimension=multiplication_matrix_dimension,
        failure_stage=failure_stage,
        failure_reason=failure_reason,
        exception_type=exception_type,
        repeated_eigenvalue_detected=repeated_eigenvalue_detected,
        diagnostics_runtime_seconds=diagnostics_runtime_seconds,
    )


# ---------------------------------------------------------------------------
# Tests: message normalization
# ---------------------------------------------------------------------------

class TestNormalizeReason:
    def test_none_returns_none(self):
        assert _normalize_reason(None) is None

    def test_replaces_numbers(self):
        result = _normalize_reason("Matrix has rank 5, expected 3")
        assert "5" not in result
        assert "3" not in result
        assert "{n}" in result

    def test_preserves_structure(self):
        result = _normalize_reason(
            "No verified Waring decomposition found. lower_bound=6, "
            "tried charts=['x', 'y', 'z'], tried p=[3, 4, 2, 5, 1, 6]"
        )
        assert "lower_bound={n}" in result
        assert "p=[{n}, {n}, {n}, {n}, {n}, {n}]" in result


class TestParseCaseIndex:
    def test_standard_id(self):
        assert _parse_case_index("d04_r03_i0007") == 7

    def test_invalid_id_returns_zero(self):
        assert _parse_case_index("bad_id") == 0
        assert _parse_case_index("") == 0


# ---------------------------------------------------------------------------
# Tests: FailureCharacterizationRecord
# ---------------------------------------------------------------------------

class TestFailureCharacterizationRecord:
    def test_from_large_result(self):
        r = _make_result("d04_r03_i0000", 4, 3, False,
                         failure_stage="C_quotient_basis",
                         failure_reason="No verified Waring decomposition found. lower_bound=3",
                         exception_type="RuntimeError",
                         repeated_eigenvalue_detected=False)
        fc = FailureCharacterizationRecord.from_large_result(r)
        assert fc.case_id == "d04_r03_i0000"
        assert fc.degree == 4
        assert fc.true_rank == 3
        assert fc.failure_stage == "C_quotient_basis"
        assert fc.normalized_reason is not None
        assert "{n}" in fc.normalized_reason


# ---------------------------------------------------------------------------
# Tests: build_failure_dataset
# ---------------------------------------------------------------------------

class TestBuildFailureDataset:
    def test_filters_only_failures(self):
        results = [
            _make_result("a", 3, 1, True),
            _make_result("b", 3, 2, False, failure_stage="C_quotient_basis"),
            _make_result("c", 4, 1, True),
            _make_result("d", 4, 2, False, failure_stage="E_joint_eigen"),
        ]
        failures = build_failure_dataset(results)
        assert len(failures) == 2
        assert all(isinstance(f, FailureCharacterizationRecord) for f in failures)

    def test_empty_when_all_success(self):
        results = [
            _make_result("a", 3, 1, True),
            _make_result("b", 3, 2, True),
        ]
        failures = build_failure_dataset(results)
        assert len(failures) == 0


# ---------------------------------------------------------------------------
# Tests: CSV writers
# ---------------------------------------------------------------------------

class TestFailureCasesCSV:
    def test_write_readable_csv(self):
        fc = FailureCharacterizationRecord(
            case_id="d04_r03_i0000", seed=42, degree=4, true_rank=3,
            catalecticant_lower_bound=3, rank_certified=True,
            failure_stage="C_quotient_basis",
            failure_reason="test reason with 42",
            exception_type="RuntimeError",
            repeated_eigenvalue_detected=False,
            runtime_seconds=0.5,
            diagnostics_runtime_seconds=0.1,
            selected_p=2, selected_chart="x",
            quotient_basis_dimension=10,
            multiplication_matrix_dimension=3,
        )
        # Test with temp file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_failure_cases_csv([fc], f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "d04_r03_i0000" in content
                assert "C_quotient_basis" in content
                # Verify CSV schema
                reader = csv.DictReader(io.StringIO(content))
                rows = list(reader)
                assert len(rows) == 1
                assert rows[0]["case_id"] == "d04_r03_i0000"
            finally:
                os.unlink(f.name)

    def test_empty_list_writes_header_only(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_failure_cases_csv([], f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "case_id" in content
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Tests: failure rates
# ---------------------------------------------------------------------------

class TestFailureRates:
    def test_per_cell_denominator(self):
        results = [
            _make_result("a", 3, 1, True),
            _make_result("b", 3, 1, False, failure_stage="C_quotient_basis"),
            _make_result("c", 3, 2, True),
            _make_result("d", 3, 2, True),
        ]
        rates = compute_failure_rates_by_dr(results)
        assert len(rates) == 2  # two cells
        r1 = [r for r in rates if r["true_rank"] == 1][0]
        r2 = [r for r in rates if r["true_rank"] == 2][0]
        assert r1["N"] == 2
        assert r1["failure_rate"] == 0.5
        assert r1["C_quotient_basis_failure_rate"] == 0.5
        assert r2["N"] == 2
        assert r2["failure_rate"] == 0.0

    def test_empty_results(self):
        rates = compute_failure_rates_by_dr([])
        assert rates == []

    def test_csv_writer(self):
        rates = [{"degree": 3, "true_rank": 1, "N": 2,
                  "success_count": 1, "failure_count": 1,
                  "failure_rate": 0.5,
                  "C_quotient_basis_failure_rate": 0.5,
                  "E_joint_eigen_failure_rate": 0.0,
                  "F_weights_failure_rate": 0.0}]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_failure_rates_csv(rates, f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "degree" in content
                assert "0.500000" in content
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Tests: success transitions
# ---------------------------------------------------------------------------

class TestSuccessTransitions:
    def test_basic_transitions(self):
        results = []
        # d=3: r=1: 24/25 success (96%), r=2: 22/25 (88%), r=3: 5/25 (20%)
        # d=4: r=1: 25/25 (100%), r=2: 20/25 (80%), r=3: 10/25 (40%), r=4: 0/25 (0%)
        for d, rk_pairs in [(3, [(1, 24), (2, 22), (3, 5)]),
                             (4, [(1, 25), (2, 20), (3, 10), (4, 0)])]:
            for rk, succ in rk_pairs:
                for i in range(25):
                    results.append(
                        _make_result(f"d{d:02d}_r{rk:02d}_i{i:04d}",
                                     d, rk, i < succ)
                    )
        transitions = compute_success_transitions(results)
        assert len(transitions) == 2

        t3 = [t for t in transitions if t["degree"] == 3][0]
        t4 = [t for t in transitions if t["degree"] == 4][0]

        # d=3: rates: 0.96, 0.88, 0.20
        assert t3["empirical_success_transition_80pct"] == 3  # r=3 at 20% < 80%
        assert t3["empirical_success_transition_50pct"] == 3  # r=3 at 20% < 50%
        assert t3["empirical_success_transition_0pct"] is None  # no 0% cell

        # d=4: rates: 1.0, 0.80, 0.40, 0.0
        assert t4["empirical_success_transition_80pct"] == 3  # r=3 at 40% < 80%
        assert t4["empirical_success_transition_50pct"] == 3  # r=3 at 40% < 50%
        assert t4["empirical_success_transition_0pct"] == 4  # r=4 at 0%

    def test_all_success_no_transitions(self):
        results = [_make_result(f"a{i}", 3, 1, True) for i in range(10)]
        transitions = compute_success_transitions(results)
        t = transitions[0]
        assert t["empirical_success_transition_80pct"] is None
        assert t["empirical_success_transition_50pct"] is None
        assert t["empirical_success_transition_0pct"] is None


# ---------------------------------------------------------------------------
# Tests: message taxonomy
# ---------------------------------------------------------------------------

class TestMessageTaxonomy:
    def test_groups_by_normalized_reason(self):
        failures = [
            FailureCharacterizationRecord(
                case_id=f"c{i}", seed=1, degree=3, true_rank=2,
                catalecticant_lower_bound=2, rank_certified=True,
                failure_stage="C_quotient_basis",
                failure_reason=f"Matrix rank {i+3} exceeded",
                exception_type="RuntimeError",
                repeated_eigenvalue_detected=False,
                runtime_seconds=0.1, diagnostics_runtime_seconds=0.0,
                normalized_reason="Matrix rank {n} exceeded",
            )
            for i in range(3)
        ]
        # Add one with different exception
        failures.append(FailureCharacterizationRecord(
            case_id="c_other", seed=1, degree=3, true_rank=2,
            catalecticant_lower_bound=2, rank_certified=True,
            failure_stage="C_quotient_basis",
            failure_reason="Different error 99",
            exception_type="ValueError",
            repeated_eigenvalue_detected=False,
            runtime_seconds=0.1, diagnostics_runtime_seconds=0.0,
            normalized_reason="Different error {n}",
        ))
        taxonomy = c_quotient_basis_message_taxonomy(failures)
        assert len(taxonomy) == 2

    def test_excludes_non_C_failures(self):
        failures = [
            FailureCharacterizationRecord(
                case_id="c", seed=1, degree=3, true_rank=2,
                catalecticant_lower_bound=2, rank_certified=True,
                failure_stage="E_joint_eigen",
                failure_reason="eigenvalue issue",
                exception_type="RuntimeError",
                repeated_eigenvalue_detected=True,
                runtime_seconds=0.1, diagnostics_runtime_seconds=0.0,
            ),
            FailureCharacterizationRecord(
                case_id="d", seed=1, degree=3, true_rank=2,
                catalecticant_lower_bound=2, rank_certified=True,
                failure_stage="C_quotient_basis",
                failure_reason="quotient error",
                exception_type="RuntimeError",
                repeated_eigenvalue_detected=False,
                runtime_seconds=0.1, diagnostics_runtime_seconds=0.0,
            ),
        ]
        taxonomy = c_quotient_basis_message_taxonomy(failures)
        assert len(taxonomy) == 1
        assert taxonomy[0]["count"] == 1


# ---------------------------------------------------------------------------
# Tests: E_joint_eigen characterization
# ---------------------------------------------------------------------------

class TestJointEigenCharacterization:
    def test_returns_fields(self):
        failures = [
            FailureCharacterizationRecord(
                case_id="c", seed=1, degree=5, true_rank=3,
                catalecticant_lower_bound=3, rank_certified=True,
                failure_stage="E_joint_eigen",
                failure_reason="repeated eigenvalue",
                exception_type="RuntimeError",
                repeated_eigenvalue_detected=True,
                runtime_seconds=1.0, diagnostics_runtime_seconds=0.5,
                selected_p=2, selected_chart="x",
                multiplication_matrix_dimension=3,
            )
        ]
        rows = characterize_joint_eigen_failures(failures)
        assert len(rows) == 1
        assert rows[0]["repeated_eigenvalue_detected"] is True
        assert rows[0]["degree"] == 5
        assert rows[0]["selected_p"] == 2


# ---------------------------------------------------------------------------
# Tests: repeated eigenvalue discrepancy
# ---------------------------------------------------------------------------

class TestRepeatedEigenDiscrepancy:
    def test_identifies_extra_cases(self):
        results = [
            _make_result("a", 3, 2, False, failure_stage="E_joint_eigen",
                         failure_reason="eig", repeated_eigenvalue_detected=True),
            _make_result("b", 3, 2, False, failure_stage="E_joint_eigen",
                         failure_reason="eig", repeated_eigenvalue_detected=True),
            _make_result("c", 3, 2, False, failure_stage="F_weights",
                         failure_reason="weight", repeated_eigenvalue_detected=True),
        ]
        failures = build_failure_dataset(results)
        disc = find_repeated_eigenvalue_discrepancy(results, failures)
        assert disc["total_repeated_eigenvalue"] == 3
        assert disc["e_joint_eigen_count"] == 2
        assert len(disc["extra_cases"]) == 1
        assert disc["extra_cases"][0]["case_id"] == "c"

    def test_no_discrepancy(self):
        results = [
            _make_result("a", 3, 2, False, failure_stage="E_joint_eigen",
                         failure_reason="eig", repeated_eigenvalue_detected=True),
            _make_result("b", 3, 2, False, failure_stage="E_joint_eigen",
                         failure_reason="eig", repeated_eigenvalue_detected=True),
        ]
        failures = build_failure_dataset(results)
        disc = find_repeated_eigenvalue_discrepancy(results, failures)
        assert disc["total_repeated_eigenvalue"] == 2
        assert disc["e_joint_eigen_count"] == 2
        assert len(disc["extra_cases"]) == 0


# ---------------------------------------------------------------------------
# Tests: F_weights case
# ---------------------------------------------------------------------------

class TestFWeightsReport:
    def test_finds_case(self):
        results = [
            _make_result("a", 3, 2, False, failure_stage="F_weights",
                         failure_reason="weight fail",
                         repeated_eigenvalue_detected=True),
            _make_result("b", 3, 2, False, failure_stage="C_quotient_basis",
                         failure_reason="quotient fail"),
        ]
        report = report_f_weights_case(results)
        assert report["found"] is True
        assert report["case_id"] == "a"
        assert report["failure_stage"] == "F_weights"

    def test_no_case_found(self):
        results = [_make_result("a", 3, 2, False, failure_stage="C_quotient_basis")]
        report = report_f_weights_case(results)
        assert report["found"] is False


# ---------------------------------------------------------------------------
# Tests: load_and_verify_formal
# ---------------------------------------------------------------------------

class TestLoadAndVerify:
    def test_verifies_counts(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            from ternary_waring.benchmark_runner import write_benchmark_results_csv
            results = [
                _make_result(f"d03_r01_i{i:04d}", 3, 1, i < 2)
                for i in range(5)
            ]
            write_benchmark_results_csv(results, f.name)
            f.close()
            try:
                loaded = load_and_verify_formal(f.name, expected_total=5,
                                                expected_success=2,
                                                expected_failure=3)
                assert len(loaded) == 5
            finally:
                os.unlink(f.name)

    def test_raises_on_mismatch(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            from ternary_waring.benchmark_runner import write_benchmark_results_csv
            results = [_make_result(f"d03_r01_i{i:04d}", 3, 1, True) for i in range(3)]
            write_benchmark_results_csv(results, f.name)
            f.close()
            try:
                with pytest.raises(ValueError):
                    load_and_verify_formal(f.name, expected_total=10,
                                           expected_success=3,
                                           expected_failure=0)
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Tests: freeze_formal_checksums
# ---------------------------------------------------------------------------

class TestFreezeChecksums:
    def test_creates_checksum_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname in ["experiment_manifest.json", "case_manifest.csv",
                           "raw_results.csv"]:
                with open(os.path.join(tmpdir, fname), "w") as f:
                    f.write(f"test content {fname}")
            checksums = freeze_formal_checksums(tmpdir)
            assert len(checksums) == 3
            assert "raw_results.csv" in checksums
            assert os.path.isfile(os.path.join(tmpdir, "CHECKSUMS.sha256"))


# ---------------------------------------------------------------------------
# Tests: eigenvalue spectrum classification
# ---------------------------------------------------------------------------

class TestEigenSpectrum:
    def test_no_data(self):
        assert _classify_eigen_spectrum(None, [1.0, 2.0]) == "no_data"
        assert _classify_eigen_spectrum([1.0], None) == "no_data"

    def test_both_distinct(self):
        assert _classify_eigen_spectrum([1.0, 2.0, 3.0], [4.0, 5.0]) == "both_distinct"

    def test_my_repeated(self):
        assert _classify_eigen_spectrum(
            [1.0, 1.0, 3.0], [4.0, 5.0, 6.0]
        ) == "My_repeated_Mz_distinct"

    def test_mz_repeated(self):
        assert _classify_eigen_spectrum(
            [1.0, 2.0, 3.0], [4.0, 4.0, 6.0]
        ) == "Mz_repeated_My_distinct"

    def test_both_repeated(self):
        assert _classify_eigen_spectrum(
            [1.0, 1.0, 3.0], [4.0, 4.0, 6.0]
        ) == "both_repeated"


# ---------------------------------------------------------------------------
# Tests: case_control CSV writer
# ---------------------------------------------------------------------------

class TestCaseControlCSV:
    def test_empty_rows(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_case_control_csv([], f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "No mixed-outcome cells found" in content
            finally:
                os.unlink(f.name)

    def test_normal_rows(self):
        rows = [
            {"degree": 4, "true_rank": 3, "pair_index": 0,
             "success_case_id": "s1", "success_zero_coordinate_count": 0,
             "success_any_zero": False, "success_min_separation": 0.8,
             "success_max_magnitude": 2.5, "success_factor_rank": 3,
             "failure_case_id": "f1", "failure_zero_coordinate_count": 2,
             "failure_any_zero": True, "failure_min_separation": 0.3,
             "failure_max_magnitude": 3.0, "failure_factor_rank": 2},
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                write_case_control_csv(rows, f.name)
                with open(f.name, "r") as fh:
                    content = fh.read()
                assert "s1" in content
                assert "f1" in content
            finally:
                os.unlink(f.name)


# ---------------------------------------------------------------------------
# Tests: c_failure_concentration
# ---------------------------------------------------------------------------

class TestCFailureConcentration:
    def test_counts_by_cell(self):
        failures = [
            FailureCharacterizationRecord(
                case_id=f"c{i}", seed=1, degree=3, true_rank=2,
                catalecticant_lower_bound=2, rank_certified=True,
                failure_stage="C_quotient_basis",
                failure_reason="err", exception_type="RuntimeError",
                repeated_eigenvalue_detected=False,
                runtime_seconds=0.1, diagnostics_runtime_seconds=0.0,
            )
            for i in range(5)
        ]
        failures.append(FailureCharacterizationRecord(
            case_id="other", seed=1, degree=3, true_rank=2,
            catalecticant_lower_bound=2, rank_certified=True,
            failure_stage="E_joint_eigen",
            failure_reason="eig err", exception_type="RuntimeError",
            repeated_eigenvalue_detected=True,
            runtime_seconds=0.1, diagnostics_runtime_seconds=0.0,
        ))
        conc = c_failure_concentration(failures)
        assert len(conc) == 1
        assert conc[0]["C_failure_count"] == 5


# ---------------------------------------------------------------------------
# Tests: empty subsets safe
# ---------------------------------------------------------------------------

class TestEmptySubsets:
    """Ensure all functions handle empty inputs gracefully."""

    def test_empty_failure_dataset(self):
        failures = build_failure_dataset([])
        assert failures == []

    def test_empty_failure_rates(self):
        rates = compute_failure_rates_by_dr([])
        assert rates == []

    def test_empty_success_transitions(self):
        transitions = compute_success_transitions([])
        assert transitions == []

    def test_empty_message_taxonomy(self):
        taxonomy = c_quotient_basis_message_taxonomy([])
        assert taxonomy == []

    def test_empty_joint_eigen(self):
        rows = characterize_joint_eigen_failures([])
        assert rows == []

    def test_empty_f_weights(self):
        report = report_f_weights_case([])
        assert report["found"] is False

    def test_empty_discrepancy(self):
        disc = find_repeated_eigenvalue_discrepancy([], [])
        assert disc["total_repeated_eigenvalue"] == 0
        assert disc["e_joint_eigen_count"] == 0
        assert disc["extra_cases"] == []

    def test_empty_concentration(self):
        conc = c_failure_concentration([])
        assert conc == []


# ---------------------------------------------------------------------------
# Tests: Output CSV schemas
# ---------------------------------------------------------------------------

class TestCSVSchema:
    """Verify CSV files from writers have correct columns and data types."""

    def _write_and_read(self, writer_fn, data, expected_columns):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.close()
            try:
                writer_fn(data, f.name)
                with open(f.name, "r", encoding="utf-8") as fh:
                    reader = csv.DictReader(fh)
                    rows = list(reader)
                    if rows:
                        for col in expected_columns:
                            assert col in rows[0], f"Column {col} missing"
                return rows
            finally:
                os.unlink(f.name)

    def test_failure_rates_schema(self):
        rates = [{"degree": 3, "true_rank": 1, "N": 25,
                  "success_count": 20, "failure_count": 5,
                  "failure_rate": 0.2,
                  "C_quotient_basis_failure_rate": 0.12,
                  "E_joint_eigen_failure_rate": 0.08,
                  "F_weights_failure_rate": 0.0}]
        self._write_and_read(write_failure_rates_csv, rates,
                             ["degree", "true_rank", "N", "failure_rate"])

    def test_success_transitions_schema(self):
        transitions = [{
            "degree": 3,
            "empirical_success_transition_80pct": None,
            "empirical_success_transition_50pct": 3,
            "empirical_success_transition_0pct": None,
            "success_rate_sequence": [0.96, 0.88, 0.2],
        }]
        rows = self._write_and_read(write_success_transitions_csv, transitions,
                                    ["degree", "empirical_success_transition_80pct"])
        # Verify sequence was stored
        assert "0.96" in rows[0]["success_rate_sequence"]

    def test_repeated_eigen_discrepancy_schema(self):
        disc = {
            "total_repeated_eigenvalue": 149,
            "e_joint_eigen_count": 148,
            "extra_cases": [{"case_id": "x", "degree": 7, "true_rank": 6,
                             "solver_success": False,
                             "failure_stage": "F_weights",
                             "failure_reason": "test"}],
            "explanation": "test explanation",
        }
        self._write_and_read(write_repeated_eigenvalue_discrepancy_csv, disc, [])

    def test_f_weights_report_schema(self):
        report = {"found": True, "count": 1, "case_id": "x", "degree": 7}
        self._write_and_read(write_f_weights_case_report_csv, report, [])
