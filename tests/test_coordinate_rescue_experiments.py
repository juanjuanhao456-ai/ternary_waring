"""Integration tests for the controlled coordinate-rescue experiment layer."""

import os
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pytest

from ternary_waring import generate_waring_polynomial
from ternary_waring.benchmark_runner import LargeBenchmarkResult
from ternary_waring.coordinate_rescue_experiments import (
    TRANSFORM_MATRICES,
    _inverse_map_decomposition,
    _run_case_with_timeout,
    _worker_error_result,
    build_experiment_fingerprint,
    classify_trace,
    observe_solver_stages,
    run_coordinate_rescue_cases,
    transform_polynomial,
)
from ternary_waring.solver import solve_waring


def _case(case_id="d04_r03_i0000", degree=4, rank=3):
    return LargeBenchmarkResult(
        case_id=case_id,
        seed=0,
        degree=degree,
        true_rank=rank,
        catalecticant_lower_bound=rank,
        rank_certified=True,
        failure_stage="C_quotient_basis",
        failure_reason="baseline C failure",
    )


def _fingerprint(path, *, timeout=None, count=1):
    return build_experiment_fingerprint(
        global_seed=2027,
        residual_tol=1e-10,
        formal_results_path=path,
        expected_case_count=count,
        case_timeout_seconds=timeout,
    )


def _sleeping_case_process_entry(payload, result_queue):
    time.sleep(2)


def test_transformations_are_unimodular_unique_and_deterministic():
    first = [(item["id"], item["A"].tolist()) for item in TRANSFORM_MATRICES]
    second = [(item["id"], item["A"].tolist()) for item in TRANSFORM_MATRICES]
    assert first == second
    assert TRANSFORM_MATRICES[0]["id"] == "I"
    assert len({tuple(item["A"].ravel()) for item in TRANSFORM_MATRICES}) == len(TRANSFORM_MATRICES)
    assert all(abs(abs(np.linalg.det(item["A"])) - 1.0) < 1e-10 for item in TRANSFORM_MATRICES)
    assert any(np.count_nonzero(item["A"]) >= 6 for item in TRANSFORM_MATRICES[1:])


def test_polynomial_transform_and_inverse_factor_mapping_round_trip():
    original = generate_waring_polynomial(
        4, [1, 2, 3], [(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )
    transform = next(item for item in TRANSFORM_MATRICES if item["id"] == "Full3")
    transformed = transform_polynomial(original, transform["A"])
    result = solve_waring(transformed)
    original_ok, residual, reconstructed = _inverse_map_decomposition(
        result, transform["A"], original,
    )
    assert original_ok is True
    assert reconstructed is not None
    assert residual < 1e-10


def test_identity_control_preserves_polynomial_coefficients():
    original = generate_waring_polynomial(3, [2], [(1, -2, 3)])
    identity = TRANSFORM_MATRICES[0]["A"]
    transformed = transform_polynomial(original, identity)
    assert transformed.ordinary_vector() == original.ordinary_vector()


def test_stage_trace_observes_successful_baseline_pipeline_without_changing_result():
    poly = generate_waring_polynomial(4, [1, 2, 3], [(1, 1, 2), (1, 2, 1), (1, -1, 1)])
    with observe_solver_stages() as trace:
        result = solve_waring(poly)
    assert result.residual < 1e-10
    assert trace.quotient_basis_succeeded is True
    assert trace.joint_eigen_succeeded is True
    assert trace.weights_succeeded is True
    assert trace.residual_succeeded is True
    assert classify_trace(trace, solver_succeeded=True) == "solver_success"


def test_trace_distinguishes_c_to_e_failure_without_error_string_guessing():
    poly = generate_waring_polynomial(4, [1, 2, 3], [(1, 1, 2), (1, 2, 1), (1, -1, 1)])
    with patch("ternary_waring.solver.recover_affine_points", side_effect=ValueError("opaque")):
        with observe_solver_stages() as trace:
            with pytest.raises(RuntimeError):
                solve_waring(poly, chart="x", p_candidates=[2])
    assert trace.quotient_basis_succeeded is True
    assert trace.joint_eigen_succeeded is False
    assert classify_trace(trace, solver_succeeded=False) == "E_joint_eigen"


def test_trace_distinguishes_c_to_f_failure_without_error_string_guessing():
    poly = generate_waring_polynomial(4, [1, 2, 3], [(1, 1, 2), (1, 2, 1), (1, -1, 1)])
    with patch("ternary_waring.solver.recover_weights", side_effect=ValueError("opaque")):
        with observe_solver_stages() as trace:
            with pytest.raises(RuntimeError):
                solve_waring(poly, chart="x", p_candidates=[2])
    assert trace.quotient_basis_succeeded is True
    assert trace.joint_eigen_succeeded is True
    assert trace.weights_succeeded is False
    assert classify_trace(trace, solver_succeeded=False) == "F_weights"


def test_c_stage_escape_is_distinct_from_original_reconstruction_failure():
    poly = generate_waring_polynomial(4, [1, 2, 3], [(1, 1, 2), (1, 2, 1), (1, -1, 1)])
    with observe_solver_stages() as trace:
        result = solve_waring(poly)
    assert trace.quotient_basis_succeeded is True
    assert result.residual < 1e-10
    with patch(
        "ternary_waring.coordinate_rescue_experiments.decomposition_residual",
        return_value=1e-3,
    ):
        ok, residual, _ = _inverse_map_decomposition(
            result, np.eye(3), poly,
        )
    assert ok is False
    assert residual >= 1e-10


def test_timeout_is_recorded_separately_from_solver_failure():
    payload = {
        "case_id": "d04_r03_i0000",
        "degree": 4,
        "true_rank": 3,
        "rank_certified": True,
        "failure_stage": "C_quotient_basis",
        "failure_reason": "baseline C failure",
        "global_seed": 2027,
        "residual_tol": 1e-10,
        "output_dir": "",
        "experiment_fingerprint": "test",
    }
    outcome, result = _run_case_with_timeout(
        payload, 0.05, process_target=_sleeping_case_process_entry,
    )
    assert outcome == "timeout"
    assert result.timed_out is True
    assert result.worker_error is False


def test_worker_error_is_returned_as_infrastructure_error():
    payload = {"case_id": "d04_r03_i0000", "degree": 4, "true_rank": 3}
    result = _worker_error_result(payload, "boom", "RuntimeError")
    assert result.worker_error is True
    assert result.timed_out is False
    assert result.failure_reason_if_unrescued == "worker_infrastructure_error"


def test_output_directory_isolation_and_fingerprint_mismatch_refuses_resume():
    case = _case()
    with tempfile.TemporaryDirectory() as tmpdir:
        stale_path = os.path.join(tmpdir, "checkpoints")
        os.makedirs(stale_path)
        with open(os.path.join(stale_path, f"{case.case_id}.json"), "w", encoding="utf-8") as handle:
            handle.write('{"completed": true, "experiment_fingerprint": "stale"}')
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            run_coordinate_rescue_cases(
                [case],
                output_dir=tmpdir,
                workers=1,
                resume=True,
                formal_results_path=__file__,
                expected_case_count=1,
                case_timeout_seconds=1.0,
            )


def test_empty_input_is_safe():
    with tempfile.TemporaryDirectory() as tmpdir:
        run = run_coordinate_rescue_cases(
            [],
            output_dir=tmpdir,
            workers=1,
            resume=True,
            formal_results_path=__file__,
            expected_case_count=0,
        )
    assert run.is_complete is True
    assert run.all_results == []
