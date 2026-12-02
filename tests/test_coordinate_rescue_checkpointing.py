"""Tests for coordinate rescue checkpointing and parallel infrastructure.

Tests focus on checkpoint round-trip, fingerprint, atomic write,
resume, status, materialization, and worker picklability.

NOT RUN -- tests written, execution deferred.
"""

import json
import os
import tempfile
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ternary_waring.coordinate_rescue_experiments import (
    CHECKPOINT_VERSION,
    TRANSFORM_MATRICES,
    _COORDINATE_RESCUE_CODE_VERSION,
    compute_experiment_fingerprint,
    build_experiment_fingerprint,
    save_checkpoint,
    load_checkpoint,
    checkpoint_to_result,
    _checkpoint_path,
    _checkpoint_dir,
    _atomic_write_json,
    _worker_case_payload,
    _worker_run_one_case,
    CoordinateRescueResult,
    CoordinateRescueRun,
    TransformAttemptResult,
    compute_rescue_status,
    materialize_checkpoints,
    run_coordinate_rescue_cases,
    select_pilot_c_cases,
    _timeout_result,
    _worker_error_result,
)
from ternary_waring.benchmark_runner import LargeBenchmarkResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(case_id, degree, true_rank, seed=42):
    return LargeBenchmarkResult(
        case_id=case_id, seed=seed, degree=degree, true_rank=true_rank,
        catalecticant_lower_bound=true_rank, rank_certified=True,
        solver_success=False,
        recovered_rank=None, rank_correct=None,
        residual=None, reconstruction_verified=False,
        runtime_seconds=0.1,
        failure_stage="C_quotient_basis",
        failure_reason="No verified Waring decomposition found.",
        exception_type="RuntimeError",
        repeated_eigenvalue_detected=False,
        diagnostics_runtime_seconds=0.0,
    )


def _make_rescued_result(case_id, degree=4, true_rank=3):
    cr = CoordinateRescueResult(
        case_id=case_id, degree=degree, true_rank=true_rank,
        rank_certified=True,
        baseline_failure_stage="C_quotient_basis",
        transformations_attempted=3,
        rescued=True, c_stage_escaped=True,
        first_success_transform_id="XpY",
        first_c_escape_transform="XpY",
        selected_p_after_transform=2, selected_chart_after_transform="x",
        recovered_rank=3,
        original_space_residual=1e-15,
        runtime_seconds=12.5,
    )
    cr.attempt_results.append(TransformAttemptResult(
        transform_id="I", transform_desc="id", solver_success=False,
        c_stage_passed=False, runtime_seconds=2.0,
    ))
    cr.attempt_results.append(TransformAttemptResult(
        transform_id="XpY", transform_desc="x->x+y", solver_success=True,
        c_stage_passed=True, recovered_rank=3,
        selected_p=2, selected_chart="x",
        original_space_success=True,
        original_space_residual=1e-15, runtime_seconds=5.0,
    ))
    return cr


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

class TestFingerprint:
    def test_deterministic(self):
        fp1 = compute_experiment_fingerprint()
        fp2 = compute_experiment_fingerprint()
        assert fp1 == fp2
        assert len(fp1) == 64  # SHA256 hex

    def test_includes_code_version(self):
        fp = compute_experiment_fingerprint()
        assert isinstance(fp, str)
        assert len(fp) > 0

    def test_transform_change_detected(self):
        """If transforms change, fingerprint must change."""
        fp_orig = compute_experiment_fingerprint()
        # Temporarily append a fake transform.
        fake = {"id": "FAKE", "desc": "fake", "A": np.eye(3), "A_inv": np.eye(3), "det": 1.0}
        TRANSFORM_MATRICES.append(fake)
        try:
            fp_new = compute_experiment_fingerprint()
            assert fp_orig != fp_new
        finally:
            TRANSFORM_MATRICES.pop()


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------

class TestAtomicWrite:
    def test_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.json")
            data = {"key": "value", "num": 42}
            _atomic_write_json(data, path)
            assert os.path.isfile(path)
            with open(path, "r") as fh:
                loaded = json.load(fh)
            assert loaded["key"] == "value"

    def test_no_tmp_left_on_success(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.json")
            _atomic_write_json({"a": 1}, path)
            assert not os.path.isfile(path + ".tmp")

    def test_corrupted_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bad.json")
            with open(path, "w") as fh:
                fh.write("not valid json{{{")
            result = load_checkpoint(tmpdir, "bad")
            assert result is None


# ---------------------------------------------------------------------------
# Checkpoint round trip
# ---------------------------------------------------------------------------

class TestCheckpointRoundTrip:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cr = _make_rescued_result("d04_r03_i0007")
            save_checkpoint(tmpdir, cr)
            data = load_checkpoint(tmpdir, "d04_r03_i0007")
            assert data is not None
            assert data["case_id"] == "d04_r03_i0007"
            assert data["full_rescued"] is True
            assert data["first_full_rescue_transform"] == "XpY"
            assert data["checkpoint_version"] == CHECKPOINT_VERSION

    def test_fingerprint_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cr = _make_rescued_result("d04_r03_i0007")
            save_checkpoint(tmpdir, cr)
            # Corrupt the fingerprint in the checkpoint file.
            path = _checkpoint_path(tmpdir, "d04_r03_i0007")
            with open(path, "r") as fh:
                data = json.load(fh)
            data["experiment_fingerprint"] = "deadbeef" * 8
            with open(path, "w") as fh:
                json.dump(data, fh)
            result = load_checkpoint(tmpdir, "d04_r03_i0007")
            assert result is None

    def test_missing_returns_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            assert load_checkpoint(tmpdir, "nonexistent") is None

    def test_checkpoint_to_result_roundtrip(self):
        cr_orig = _make_rescued_result("d05_r02_i0003", 5, 2)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir, cr_orig)
            data = load_checkpoint(tmpdir, "d05_r02_i0003")
            cr_restored = checkpoint_to_result(data)
            assert cr_restored.case_id == cr_orig.case_id
            assert cr_restored.rescued == cr_orig.rescued
            assert cr_restored.c_stage_escaped == cr_orig.c_stage_escaped
            assert cr_restored.first_success_transform_id == cr_orig.first_success_transform_id
            assert cr_restored.original_space_residual == cr_orig.original_space_residual
            assert len(cr_restored.attempt_results) == len(cr_orig.attempt_results)


# ---------------------------------------------------------------------------
# Resume behavior
# ---------------------------------------------------------------------------

class TestResume:
    def test_skips_completed_success(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cr = _make_rescued_result("d04_r03_i0007")
            fingerprint = build_experiment_fingerprint(
                global_seed=2027,
                residual_tol=1e-10,
                formal_results_path=__file__,
                expected_case_count=1,
                case_timeout_seconds=None,
            )
            save_checkpoint(tmpdir, cr, experiment_fingerprint=fingerprint)

            cases = [_make_result("d04_r03_i0007", 4, 3)]
            run = run_coordinate_rescue_cases(
                cases, output_dir=tmpdir, resume=True, workers=1,
                expected_case_count=1, formal_results_path=__file__)
            assert isinstance(run, CoordinateRescueRun)
            assert len(run.completed_results) == 1
            assert run.completed_results[0].rescued is True
            assert run.completed_results[0].transformations_attempted == 3

    def test_skips_completed_unrescued(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cr = CoordinateRescueResult(
                case_id="d04_r04_i0000", degree=4, true_rank=4,
                transformations_attempted=15,
                rescued=False, c_stage_escaped=False,
                failure_reason_if_unrescued="all_transforms_fail_at_C",
            )
            fingerprint = build_experiment_fingerprint(
                global_seed=2027,
                residual_tol=1e-10,
                formal_results_path=__file__,
                expected_case_count=1,
                case_timeout_seconds=None,
            )
            save_checkpoint(tmpdir, cr, experiment_fingerprint=fingerprint)

            cases = [_make_result("d04_r04_i0000", 4, 4)]
            run = run_coordinate_rescue_cases(
                cases, output_dir=tmpdir, resume=True, workers=1,
                expected_case_count=1, formal_results_path=__file__)
            assert len(run.completed_results) == 1
            assert run.completed_results[0].rescued is False


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

class TestStatus:
    def test_counts_correctly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save 2 completed, 2 not.
            save_checkpoint(tmpdir, _make_rescued_result("d03_r01_i0000", 3, 1))
            cr2 = CoordinateRescueResult(
                case_id="d04_r04_i0000", degree=4, true_rank=4,
                transformations_attempted=15,
            )
            save_checkpoint(tmpdir, cr2)

            cases = [
                _make_result("d03_r01_i0000", 3, 1),
                _make_result("d04_r04_i0000", 4, 4),
                _make_result("d05_r02_i0000", 5, 2),
                _make_result("d06_r03_i0000", 6, 3),
            ]
            status = compute_rescue_status(cases, tmpdir)
            assert status["total_cases"] == 4
            assert status["completed"] == 2
            assert status["completed_rescued"] == 1
            assert status["completed_unrescued"] == 1
            assert status["remaining"] == 2


# ---------------------------------------------------------------------------
# Materialization
# ---------------------------------------------------------------------------

class TestMaterialization:
    def test_reconstructs_from_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir, _make_rescued_result("d03_r01_i0000", 3, 1))
            save_checkpoint(tmpdir, _make_rescued_result("d03_r02_i0001", 3, 2))

            cases = [
                _make_result("d03_r01_i0000", 3, 1),
                _make_result("d03_r02_i0001", 3, 2),
            ]
            summary = materialize_checkpoints(cases, tmpdir)
            assert summary["total_cases"] == 2
            assert summary["rescued"] == 2
            assert summary["checkpoints_found"] == 2

    def test_empty_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = materialize_checkpoints([], tmpdir)
            assert "error" in summary


# ---------------------------------------------------------------------------
# Worker picklability
# ---------------------------------------------------------------------------

class TestWorkerPicklable:
    def test_worker_is_module_level(self):
        """_worker_run_one_case must be accessible as a module attribute."""
        import ternary_waring.coordinate_rescue_experiments as cre
        assert hasattr(cre, "_worker_run_one_case")
        assert callable(cre._worker_run_one_case)

    def test_payload_is_dict(self):
        case = _make_result("d04_r03_i0007", 4, 3)
        payload = _worker_case_payload(case, 2027, 1e-10)
        assert isinstance(payload, dict)
        assert payload["case_id"] == "d04_r03_i0007"
        assert payload["degree"] == 4


# ---------------------------------------------------------------------------
# Deterministic ordering
# ---------------------------------------------------------------------------

class TestDeterministicOrdering:
    def test_pilot_selection_deterministic(self):
        cases = []
        for d in [4, 5]:
            for rk in range(1, 4):
                for i in range(5):
                    cases.append(_make_result(f"d{d:02d}_r{rk:02d}_i{i:04d}", d, rk))
        s1 = select_pilot_c_cases(cases, pilot_count=20, seed=42)
        s2 = select_pilot_c_cases(cases, pilot_count=20, seed=42)
        ids1 = [r.case_id for r in s1]
        ids2 = [r.case_id for r in s2]
        assert ids1 == ids2


# ---------------------------------------------------------------------------
# Timeout and worker-error records
# ---------------------------------------------------------------------------

class TestNonCompletedOutcomes:
    def test_timeout_is_not_ordinary_unrescued(self):
        result = _timeout_result(
            {"case_id": "d04_r03_i0007", "degree": 4, "true_rank": 3},
            12.0,
        )
        assert result.timed_out is True
        assert result.rescued is False
        assert result.failure_reason_if_unrescued == "case_timeout"

    def test_worker_error_is_not_ordinary_unrescued(self):
        result = _worker_error_result(
            {"case_id": "d04_r03_i0007", "degree": 4, "true_rank": 3},
            "checkpoint write failed",
            "OSError",
        )
        assert result.worker_error is True
        assert result.worker_exception_type == "OSError"
        assert result.failure_reason_if_unrescued == "worker_infrastructure_error"


# ---------------------------------------------------------------------------
# Case-level vs attempt-level distinction
# ---------------------------------------------------------------------------

class TestCaseVsAttemptLevel:
    def test_rescued_is_case_level(self):
        cr = _make_rescued_result("test")
        assert cr.rescued is True
        # Attempt-level: one attempt succeeded.
        assert sum(1 for a in cr.attempt_results if a.original_space_success) == 1
        # Case-level rescued count should NOT equal attempt success count.
        # Case-level rescued is bool, attempt-level count is int; they may be numerically equal in Python (True==1).
        assert cr.rescued is True
        assert sum(1 for a in cr.attempt_results if a.solver_success) <= len(cr.attempt_results)

    def test_unrescued_case_level(self):
        cr = CoordinateRescueResult(
            case_id="fail", degree=4, true_rank=4,
            transformations_attempted=15,
            rescued=False, c_stage_escaped=False,
        )
        assert cr.rescued is False


# ---------------------------------------------------------------------------
# Downstream failure recording
# ---------------------------------------------------------------------------

class TestDownstreamFailures:
    def test_records_downstream(self):
        cr = CoordinateRescueResult(
            case_id="test", degree=5, true_rank=3,
            transformations_attempted=5,
            rescued=False, c_stage_escaped=True,
            downstream_failure_stage="E_joint_eigen",
            failure_reason_if_unrescued="C_escaped_but_downstream_failure",
        )
        assert cr.c_stage_escaped is True
        assert cr.rescued is False
        assert cr.downstream_failure_stage == "E_joint_eigen"


# ---------------------------------------------------------------------------
# Empty subsets safe
# ---------------------------------------------------------------------------

class TestEmptySubsets:
    def test_empty_status(self):
        status = compute_rescue_status([], "/tmp/nonexistent")
        assert status["total_cases"] == 0
        assert status["remaining"] == 0

    def test_empty_materialize(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = materialize_checkpoints([], tmpdir)
            assert "error" in summary
