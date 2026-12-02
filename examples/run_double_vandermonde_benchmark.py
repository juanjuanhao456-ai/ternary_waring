"""Run and save held-out Double Vandermonde benchmarks.

The default command generates the frozen 45-case seed-2027 manifest::

    python examples/run_double_vandermonde_benchmark.py
"""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import queue
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.double_vandermonde_sparse.benchmark import (
    DoubleVandermondeBenchmarkCase,
    DoubleVandermondeBenchmarkResult,
    GeneralExtensionV1Case,
    NumericalBoundaryV1Case,
    benchmark_double_vandermonde_case,
    benchmark_general_waring_case_with_retry,
    generate_double_vandermonde_correctness_cases,
    generate_double_vandermonde_general_extension_v1_cases,
    generate_double_vandermonde_general_extension_v1_pilot_cases,
    generate_double_vandermonde_numerical_boundary_v1_cases,
    generate_double_vandermonde_numerical_boundary_v1_pilot_cases,
    generate_double_vandermonde_comparison_cases,
    generate_double_vandermonde_high_degree_cases,
    generate_double_vandermonde_scale_cases,
    generate_double_vandermonde_scale_stress_v1_cases,
    generate_double_vandermonde_stability_cases,
    generate_double_vandermonde_structured_extension_v1_cases,
    generate_double_vandermonde_structured_extension_v1_pilot_cases,
    generate_double_vandermonde_structured_large_v1_cases,
    generate_double_vandermonde_stress_cases,
    generate_general_waring_large_v1_benchmark_cases,
    generate_general_waring_large_v1_pilot_benchmark_cases,
    generate_general_waring_pilot_benchmark_cases,
    run_double_vandermonde_correctness_benchmark,
    run_double_vandermonde_high_degree_benchmark,
    run_double_vandermonde_scale_benchmark,
    run_double_vandermonde_stability_benchmark,
    run_general_waring_pilot_benchmark,
    summarize_double_vandermonde_correctness_benchmark,
    summarize_double_vandermonde_high_degree_benchmark,
    summarize_double_vandermonde_scale_benchmark,
    summarize_double_vandermonde_stability_benchmark,
    summarize_double_vandermonde_stress_benchmark,
    summarize_general_waring_pilot_benchmark,
    validate_double_vandermonde_structured_large_v1_manifest,
)
from ternary_waring.double_vandermonde_sparse.ablation import (
    ABLATION_VARIANTS,
    FIXED_GRID,
    FULL,
    NO_PRUNING,
    SINGLE_START,
    DoubleVandermondeAblationResult,
    DoubleVandermondeAblationVariantResult,
    benchmark_double_vandermonde_ablation_variant,
    compute_double_vandermonde_ablation_rank_lower_bound,
    summarize_double_vandermonde_ablation_benchmark,
)
from ternary_waring.double_vandermonde_sparse.comparison import (
    DoubleVandermondeBaselineComparisonResult,
    SolverComparisonMetrics,
    run_double_vandermonde_baseline_comparison,
    summarize_double_vandermonde_baseline_comparison,
)
from ternary_waring.double_vandermonde_sparse.baseline_native_comparison import (
    BaselineNativeComparisonResult,
    generate_baseline_native_comparison_cases,
    run_baseline_native_comparison_benchmark,
    summarize_baseline_native_comparison_benchmark,
)


def _json_ready(value: Any) -> Any:
    """Convert nested numerical values into stable JSON-compatible data."""
    if isinstance(value, np.ndarray):
        return [_json_ready(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, complex):
        return {"imag": float(value.imag), "real": float(value.real)}
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _csv_value(value: Any) -> Any:
    """Serialize non-scalar CSV cells as canonical JSON, never repr."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(
        _json_ready(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _write_results_csv(
    results: list[DoubleVandermondeBenchmarkResult],
    path: Path,
) -> None:
    columns = [field.name for field in fields(DoubleVandermondeBenchmarkResult)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    column: _csv_value(getattr(result, column))
                    for column in columns
                }
            )


def _write_json(payload: object, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_ready(payload),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")


def _atomic_write_results_csv(
    results: list[DoubleVandermondeBenchmarkResult],
    path: Path,
) -> None:
    """Replace a CSV checkpoint only after its temporary file is complete."""
    temporary_path = path.with_name(f"{path.name}.tmp")
    _write_results_csv(results, temporary_path)
    temporary_path.replace(path)


def _atomic_write_json(payload: object, path: Path) -> None:
    """Replace a JSON checkpoint only after its temporary file is complete."""
    temporary_path = path.with_name(f"{path.name}.tmp")
    _write_json(payload, temporary_path)
    temporary_path.replace(path)


@dataclass(frozen=True)
class _ScaleStressV1ResultRecord:
    """Flat resumable result schema for one attempted scale-stress run."""

    case_id: str
    profile_id: str
    profile_code: int
    scale_level: str
    level_code: int
    degree: int
    planted_nnz: int
    planted_m: int
    planted_n: int
    search_max_m: int
    search_max_n: int
    difficulty: str
    difficulty_code: int
    replicate: int
    case_seed: int
    planted_seed: int
    node_seed: int
    support_seed: int
    weight_seed: int
    paired_group_id: str | None
    paired_identity_index: int | None
    search_scale_level: str | None
    success: bool
    outcome_class: str
    failure_reason: str | None
    failure_stage: str | None
    failure_type: str | None
    message: str
    runtime_seconds: float
    selected_m: int | None
    selected_n: int | None
    recovered_nnz: int | None
    moment_residual: float | None
    polynomial_residual: float | None
    successful_grid_count: int
    timeout_status: bool
    execution_status: str = "attempted"


_SCALE_STRESS_SOLVER_OUTCOMES = {
    "success",
    "solver_failure",
    "numerical_failure",
    "case_timeout",
}

_SCALE_STRESS_V1_PROFILE_EXECUTION_MODES = {
    "A": "automatic_grid",
    "B": "fixed_candidate_grid",
    "C": "fixed_candidate_grid",
    "D": "fixed_candidate_grid",
    "E": "automatic_grid",
}


def _write_scale_stress_results_csv(
    records: Sequence[_ScaleStressV1ResultRecord],
    path: Path,
) -> None:
    columns = [field.name for field in fields(_ScaleStressV1ResultRecord)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    column: _csv_value(getattr(record, column))
                    for column in columns
                }
            )


def _atomic_write_scale_stress_results_csv(
    records: Sequence[_ScaleStressV1ResultRecord],
    path: Path,
) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    _write_scale_stress_results_csv(records, temporary_path)
    temporary_path.replace(path)


def _read_scale_stress_results_csv(
    path: Path,
) -> list[_ScaleStressV1ResultRecord]:
    columns = [field.name for field in fields(_ScaleStressV1ResultRecord)]
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != columns:
            raise ValueError(
                "Cannot resume scale-stress-v1: results.csv schema does not "
                "match the scale-stress result type."
            )
        rows = list(reader)

    required_ints = {
        "profile_code",
        "level_code",
        "degree",
        "planted_nnz",
        "planted_m",
        "planted_n",
        "search_max_m",
        "search_max_n",
        "difficulty_code",
        "replicate",
        "case_seed",
        "planted_seed",
        "node_seed",
        "support_seed",
        "weight_seed",
        "successful_grid_count",
    }
    optional_ints = {
        "paired_identity_index",
        "selected_m",
        "selected_n",
        "recovered_nnz",
    }
    optional_floats = {
        "moment_residual",
        "polynomial_residual",
    }
    records = []
    for row in rows:
        values: dict[str, object] = dict(row)
        for name in required_ints:
            values[name] = int(row[name])
        for name in optional_ints:
            values[name] = int(row[name]) if row[name] else None
        for name in optional_floats:
            values[name] = float(row[name]) if row[name] else None
        values["runtime_seconds"] = float(row["runtime_seconds"])
        values["success"] = _parse_bool(row["success"], field_name="success")
        values["timeout_status"] = _parse_bool(
            row["timeout_status"], field_name="timeout_status"
        )
        for name in (
            "paired_group_id",
            "search_scale_level",
            "failure_reason",
            "failure_stage",
            "failure_type",
        ):
            values[name] = row[name] or None
        records.append(_ScaleStressV1ResultRecord(**values))
    return records


def _classify_scale_stress_outcome(
    result: DoubleVandermondeBenchmarkResult,
) -> str:
    """Classify scale outcomes without changing the original failure reason."""

    if result.success:
        return "success"
    if result.failure_reason == "case_timeout":
        return "case_timeout"
    if result.message in {
        "The parallel benchmark worker raised an exception.",
        "The single-case benchmark runner raised an exception.",
    }:
        return "runner_error"
    reason = (result.failure_reason or result.message).lower()
    numerical_markers = (
        "linalgerror",
        "svd did not converge",
        "non-finite",
        "nonfinite",
        "nan",
        "optimizer exception",
        "least_squares",
    )
    if result.message == "The auto-mn solver raised an exception." or any(
        marker in reason for marker in numerical_markers
    ):
        return "numerical_failure"
    return "solver_failure"


def _scale_stress_failure_details(
    result: DoubleVandermondeBenchmarkResult,
    outcome: str,
) -> tuple[str | None, str | None]:
    """Derive an auditable stage/type without changing raw failure text."""

    if outcome == "success":
        return None, None
    raw_reason = result.failure_reason or result.message
    failure_type = raw_reason.split(":", 1)[0].strip() or None
    normalized = raw_reason.lower()
    if outcome == "case_timeout":
        return "runner_budget", "case_timeout"
    if outcome == "runner_error":
        return "runner", failure_type
    if outcome == "solver_failure":
        return "solver", failure_type
    if "svd" in normalized or "linalgerror" in normalized:
        return "linear_algebra", failure_type
    if "optimizer" in normalized or "least_squares" in normalized:
        return "optimizer", failure_type
    if any(marker in normalized for marker in ("non-finite", "nonfinite", "nan")):
        return "numerical_validation", failure_type
    return "solver_numerical", failure_type


def _scale_stress_result_record(
    case: DoubleVandermondeBenchmarkCase,
    result: DoubleVandermondeBenchmarkResult,
) -> _ScaleStressV1ResultRecord:
    """Attach immutable scale manifest metadata to one solver outcome."""

    required_metadata = {
        "profile_code": case.profile_code,
        "scale_level": case.scale_level,
        "level_code": case.level_code,
        "difficulty_code": case.difficulty_code,
        "planted_seed": case.planted_seed,
        "node_seed": case.node_seed,
        "support_seed": case.support_seed,
        "weight_seed": case.weight_seed,
        "search_max_m": case.search_max_m,
        "search_max_n": case.search_max_n,
    }
    missing = [name for name, value in required_metadata.items() if value is None]
    if missing:
        raise ValueError(
            f"Scale-stress case {case.case_id!r} is missing metadata: "
            + ", ".join(missing)
        )
    outcome = _classify_scale_stress_outcome(result)
    failure_stage, failure_type = _scale_stress_failure_details(result, outcome)
    return _ScaleStressV1ResultRecord(
        case_id=case.case_id,
        profile_id=str(case.profile_id),
        profile_code=int(case.profile_code),
        scale_level=str(case.scale_level),
        level_code=int(case.level_code),
        degree=case.degree,
        planted_nnz=case.true_nnz,
        planted_m=case.true_m,
        planted_n=case.true_n,
        search_max_m=int(case.search_max_m),
        search_max_n=int(case.search_max_n),
        difficulty=case.difficulty_class,
        difficulty_code=int(case.difficulty_code),
        replicate=case.replicate,
        case_seed=case.case_seed,
        planted_seed=int(case.planted_seed),
        node_seed=int(case.node_seed),
        support_seed=int(case.support_seed),
        weight_seed=int(case.weight_seed),
        paired_group_id=case.paired_group_id,
        paired_identity_index=case.paired_identity_index,
        search_scale_level=case.search_scale_level,
        success=result.success,
        outcome_class=outcome,
        failure_reason=result.failure_reason,
        failure_stage=failure_stage,
        failure_type=failure_type,
        message=result.message,
        runtime_seconds=result.runtime_seconds,
        selected_m=result.selected_m,
        selected_n=result.selected_n,
        recovered_nnz=result.recovered_nnz,
        moment_residual=result.moment_residual,
        polynomial_residual=result.polynomial_residual,
        successful_grid_count=result.successful_grid_count,
        timeout_status=outcome == "case_timeout",
    )


def _adapt_general_extension_v1_pilot_cases(
    cases: Sequence[GeneralExtensionV1Case],
) -> list[DoubleVandermondeBenchmarkCase]:
    """Adapt G2 homogeneous cases without inventing a grid for record-only G2e."""

    adapted = []
    for source in cases:
        count = source.planted_term_count
        if source.solver_evaluable:
            true_b = source.beta_values.copy()
            true_c = source.gamma_values.copy()
            true_gamma = np.diag(source.affine_weight_values)
            true_support = tuple((index, index) for index in range(count))
            true_m = true_n = count
        else:
            true_b = np.empty(0, dtype=float)
            true_c = np.empty(0, dtype=float)
            true_gamma = np.empty((0, 0), dtype=float)
            true_support = ()
            true_m = true_n = 0
        adapted.append(
            DoubleVandermondeBenchmarkCase(
                case_id=source.case_id,
                structure_class="general_waring",
                global_seed=source.global_seed,
                case_seed=source.case_seed,
                degree=source.degree,
                true_m=true_m,
                true_n=true_n,
                true_nnz=count,
                true_b=true_b,
                true_c=true_c,
                true_Gamma=true_gamma,
                true_support=true_support,
                polynomial=source.polynomial,
                difficulty_class=source.difficulty_class,
                replicate=source.replicate,
                scale_class=source.node_scale_class,
                benchmark_layer=source.benchmark_layer,
                profile_id=source.profile_id,
                profile_code=source.profile_code,
                cost_class=source.cost_class,
                search_max_m=source.search_max_m,
                search_max_n=source.search_max_n,
                planted_term_count=count,
                chart_compatible=source.chart_compatible,
                model_class=source.model_class,
                solver_evaluable=source.solver_evaluable,
                evaluation_denominator_class=(
                    source.evaluation_denominator_class
                ),
                search_policy=source.search_policy,
                planted_a_values=tuple(float(value) for value in source.a_values),
                planted_b_values=tuple(float(value) for value in source.b_values),
                planted_c_values=tuple(float(value) for value in source.c_values),
                planted_lambda_values=tuple(
                    float(value) for value in source.lambda_values
                ),
                zero_term_index=source.zero_term_index,
            )
        )
    return adapted


def _attach_general_extension_v1_result_metadata(
    case: DoubleVandermondeBenchmarkCase,
    result: DoubleVandermondeBenchmarkResult,
) -> DoubleVandermondeBenchmarkResult:
    """Carry frozen G2 manifest metadata into a solver result row."""

    return replace(
        result,
        profile_code=case.profile_code,
        model_class=case.model_class,
        solver_evaluable=case.solver_evaluable,
        evaluation_denominator_class=case.evaluation_denominator_class,
        search_policy=case.search_policy,
        planted_a_values=case.planted_a_values,
        planted_b_values=case.planted_b_values,
        planted_c_values=case.planted_c_values,
        planted_lambda_values=case.planted_lambda_values,
        zero_term_index=case.zero_term_index,
    )


def _adapt_numerical_boundary_v1_pilot_cases(
    cases: Sequence[NumericalBoundaryV1Case],
) -> list[DoubleVandermondeBenchmarkCase]:
    """Adapt G3 numerical-boundary cases to the staged runner schema."""

    adapted = []
    for source in cases:
        count = source.planted_term_count
        true_b = source.beta_values.copy()
        true_c = source.gamma_values.copy()
        true_gamma = np.diag(source.affine_weight_values)
        true_support = tuple((index, index) for index in range(count))
        adapted.append(
            DoubleVandermondeBenchmarkCase(
                case_id=source.case_id,
                structure_class="general_waring",
                global_seed=source.global_seed,
                case_seed=source.case_seed,
                degree=source.degree,
                true_m=count,
                true_n=count,
                true_nnz=count,
                true_b=true_b,
                true_c=true_c,
                true_Gamma=true_gamma,
                true_support=true_support,
                polynomial=source.polynomial,
                difficulty_class=source.difficulty_class,
                replicate=source.replicate,
                scale_class=source.node_scale_class,
                benchmark_layer=source.benchmark_layer,
                profile_id=source.profile_id,
                profile_code=source.profile_code,
                cost_class=source.cost_class,
                search_max_m=source.search_max_m,
                search_max_n=source.search_max_n,
                planted_term_count=count,
                chart_compatible=source.chart_compatible,
                model_class=source.model_class,
                solver_evaluable=source.solver_evaluable,
                evaluation_denominator_class=(
                    source.evaluation_denominator_class
                ),
                search_policy=source.search_policy,
                planted_a_values=tuple(float(value) for value in source.a_values),
                planted_b_values=tuple(float(value) for value in source.b_values),
                planted_c_values=tuple(float(value) for value in source.c_values),
                planted_lambda_values=tuple(
                    float(value) for value in source.lambda_values
                ),
                zero_term_index=None,
                noise_multiplier=source.noise_multiplier,
                target_noise_norm=source.target_noise_norm,
                coefficient_noise_norm=source.coefficient_noise_norm,
                clean_reference_available=source.clean_reference_available,
                exact_planted_decomposition=source.exact_planted_decomposition,
            )
        )
    return adapted


def _attach_numerical_boundary_v1_result_metadata(
    case: DoubleVandermondeBenchmarkCase,
    result: DoubleVandermondeBenchmarkResult,
) -> DoubleVandermondeBenchmarkResult:
    """Carry frozen G3 metadata into a solver result row."""

    attached = replace(
        result,
        profile_code=case.profile_code,
        model_class=case.model_class,
        solver_evaluable=case.solver_evaluable,
        evaluation_denominator_class=case.evaluation_denominator_class,
        search_policy=case.search_policy,
        planted_a_values=case.planted_a_values,
        planted_b_values=case.planted_b_values,
        planted_c_values=case.planted_c_values,
        planted_lambda_values=case.planted_lambda_values,
        zero_term_index=case.zero_term_index,
        noise_multiplier=case.noise_multiplier,
        target_noise_norm=case.target_noise_norm,
        coefficient_noise_norm=case.coefficient_noise_norm,
        clean_reference_available=case.clean_reference_available,
        exact_planted_decomposition=case.exact_planted_decomposition,
    )
    if case.profile_id == "G3f":
        return replace(
            attached,
            support_recovery_evaluable=False,
            support_recovered=None,
            node_match_error=None,
            weight_match_error=None,
        )
    return attached


def _general_extension_v1_record_only_result(
    case: DoubleVandermondeBenchmarkCase,
) -> DoubleVandermondeBenchmarkResult:
    """Materialize one completed G2e row without invoking any solver path."""

    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=None,
        selected_n=None,
        recovered_nnz=None,
        success=False,
        moment_residual=None,
        polynomial_residual=None,
        runtime_seconds=0.0,
        successful_grid_count=0,
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message=(
            "record-only: planted decomposition is incompatible with the "
            "fixed x-chart; solver was not called"
        ),
        failure_reason=None,
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=None,
        search_max_n=None,
        planted_term_count=case.planted_term_count,
        chart_compatible=False,
        selected_grid_matches_matching_grid=None,
        initial_n_starts=None,
        retry_n_starts=None,
        first_stage_success=None,
        retry_executed=None,
        final_success=None,
        first_stage_runtime_seconds=None,
        retry_runtime_seconds=None,
        profile_code=case.profile_code,
        model_class=case.model_class,
        solver_evaluable=False,
        evaluation_denominator_class=case.evaluation_denominator_class,
        search_policy=case.search_policy,
        planted_a_values=case.planted_a_values,
        planted_b_values=case.planted_b_values,
        planted_c_values=case.planted_c_values,
        planted_lambda_values=case.planted_lambda_values,
        zero_term_index=case.zero_term_index,
    )


def _summarize_general_extension_v1_pilot(
    results: Sequence[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize solver and record-only G2 pilot rows with separate denominators."""

    solver_results = [result for result in results if result.solver_evaluable]
    record_only_results = [
        result for result in results if not result.solver_evaluable
    ]
    success_count = sum(result.success for result in solver_results)
    solver_count = len(solver_results)
    return {
        "total_cases": len(results),
        "solver_evaluable_count": solver_count,
        "solver_success_count": success_count,
        "solver_failure_count": solver_count - success_count,
        "solver_success_rate": (
            success_count / solver_count if solver_count else None
        ),
        "record_only_count": len(record_only_results),
        "record_only_case_ids": [result.case_id for result in record_only_results],
        "success_count": success_count,
        "total": solver_count,
        "success_rate": success_count / solver_count if solver_count else None,
        "total_runtime_seconds": sum(
            result.runtime_seconds for result in results
        ),
    }


def _summarize_numerical_boundary_v1_pilot(
    results: Sequence[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize G3 pilot rows with exact and noisy denominators separated."""

    solver_results = [result for result in results if result.solver_evaluable]
    in_model_results = [
        result
        for result in solver_results
        if result.evaluation_denominator_class == "in_model"
    ]
    noisy_results = [
        result
        for result in solver_results
        if result.evaluation_denominator_class == "noisy_non_exact_boundary"
    ]
    in_model_success_count = sum(result.success for result in in_model_results)
    noisy_success_count = sum(result.success for result in noisy_results)
    solver_success_count = sum(result.success for result in solver_results)
    in_model_count = len(in_model_results)
    noisy_count = len(noisy_results)
    return {
        "total_cases": len(results),
        "solver_evaluable_count": len(solver_results),
        "solver_success_count": solver_success_count,
        "solver_failure_count": len(solver_results) - solver_success_count,
        "in_model_count": in_model_count,
        "in_model_success_count": in_model_success_count,
        "in_model_failure_count": in_model_count - in_model_success_count,
        "in_model_success_rate": (
            in_model_success_count / in_model_count
            if in_model_count
            else None
        ),
        "noisy_non_exact_boundary_count": noisy_count,
        "noisy_non_exact_boundary_success_count": noisy_success_count,
        "noisy_non_exact_boundary_failure_count": (
            noisy_count - noisy_success_count
        ),
        "noisy_non_exact_boundary_success_rate": (
            noisy_success_count / noisy_count if noisy_count else None
        ),
        "success_count": in_model_success_count,
        "total": in_model_count,
        "success_rate": (
            in_model_success_count / in_model_count
            if in_model_count
            else None
        ),
        "total_runtime_seconds": sum(
            result.runtime_seconds for result in results
        ),
    }


_COMPARISON_METRIC_FIELDS = (
    "success",
    "recovered_rank",
    "polynomial_residual",
    "runtime_seconds",
    "failure_stage",
    "failure_reason",
    "rank_gap",
    "certified_optimal",
)
_COMPARISON_COLUMNS = (
    "case_id",
    "structure_class",
    "degree",
    "planted_nnz",
    "rank_lower_bound",
    "lower_bound_evaluable",
    *(
        f"{solver}_{field}"
        for solver in ("double_vandermonde", "baseline")
        for field in _COMPARISON_METRIC_FIELDS
    ),
)


def _comparison_result_row(
    result: DoubleVandermondeBaselineComparisonResult,
) -> dict[str, Any]:
    """Flatten one nested comparison result into a stable CSV row."""
    row = {
        "case_id": result.case_id,
        "structure_class": result.structure_class,
        "degree": result.degree,
        "planted_nnz": result.planted_nnz,
        "rank_lower_bound": result.rank_lower_bound,
        "lower_bound_evaluable": result.lower_bound_evaluable,
    }
    for solver in ("double_vandermonde", "baseline"):
        metrics = getattr(result, solver)
        for field in _COMPARISON_METRIC_FIELDS:
            row[f"{solver}_{field}"] = getattr(metrics, field)
    return row


def _write_comparison_results_csv(
    results: list[DoubleVandermondeBaselineComparisonResult],
    path: Path,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COMPARISON_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    column: _csv_value(value)
                    for column, value in _comparison_result_row(result).items()
                }
            )


def _atomic_write_comparison_results_csv(
    results: list[DoubleVandermondeBaselineComparisonResult],
    path: Path,
) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    _write_comparison_results_csv(results, temporary_path)
    temporary_path.replace(path)


def _optional_int(value: str) -> int | None:
    return int(value) if value else None


def _optional_float(value: str) -> float | None:
    return float(value) if value else None


def _comparison_metrics_from_row(
    row: dict[str, str],
    solver: str,
) -> SolverComparisonMetrics:
    prefix = f"{solver}_"
    return SolverComparisonMetrics(
        success=_parse_bool(
            row[f"{prefix}success"], field_name=f"{prefix}success"
        ),
        recovered_rank=_optional_int(row[f"{prefix}recovered_rank"]),
        polynomial_residual=_optional_float(
            row[f"{prefix}polynomial_residual"]
        ),
        runtime_seconds=float(row[f"{prefix}runtime_seconds"]),
        failure_stage=row[f"{prefix}failure_stage"] or None,
        failure_reason=row[f"{prefix}failure_reason"] or None,
        rank_gap=_optional_int(row[f"{prefix}rank_gap"]),
        certified_optimal=_parse_bool(
            row[f"{prefix}certified_optimal"],
            field_name=f"{prefix}certified_optimal",
        ),
    )


def _read_comparison_results_csv(
    path: Path,
) -> list[DoubleVandermondeBaselineComparisonResult]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _COMPARISON_COLUMNS:
            raise ValueError(
                "Cannot resume comparison benchmark: results.csv schema "
                "does not match the current comparison result type."
            )
        rows = list(reader)
    return [
        DoubleVandermondeBaselineComparisonResult(
            case_id=row["case_id"],
            structure_class=row["structure_class"],
            degree=int(row["degree"]),
            planted_nnz=int(row["planted_nnz"]),
            rank_lower_bound=_optional_int(row["rank_lower_bound"]),
            lower_bound_evaluable=_parse_bool(
                row["lower_bound_evaluable"],
                field_name="lower_bound_evaluable",
            ),
            double_vandermonde=_comparison_metrics_from_row(
                row, "double_vandermonde"
            ),
            baseline=_comparison_metrics_from_row(row, "baseline"),
        )
        for row in rows
    ]


_BASELINE_NATIVE_METRIC_FIELDS = (
    "available",
    "success",
    "recovered_rank",
    "polynomial_residual",
    "runtime_seconds",
    "rank_gap",
    "certified_optimal",
    "failure_reason",
)


def _baseline_native_metric_column(solver: str, field: str) -> str:
    if field == "available":
        return f"{solver}_solver_available"
    return f"{solver}_{field}"


_BASELINE_NATIVE_COLUMNS = (
    "case_id",
    "source_index",
    "degree",
    "planted_rank",
    "replicate",
    "chart",
    "double_vandermonde_case_available",
    "availability_reason",
    "rank_lower_bound",
    "lower_bound_evaluable",
    *(
        _baseline_native_metric_column(solver, field)
        for solver in ("double_vandermonde", "baseline")
        for field in _BASELINE_NATIVE_METRIC_FIELDS
    ),
)


def _write_baseline_native_results_csv(
    results: list[BaselineNativeComparisonResult], path: Path
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_BASELINE_NATIVE_COLUMNS)
        writer.writeheader()
        for result in results:
            row = {
                "case_id": result.case_id,
                "source_index": result.source_index,
                "degree": result.degree,
                "planted_rank": result.planted_rank,
                "replicate": result.replicate,
                "chart": result.chart,
                "double_vandermonde_case_available": (
                    result.double_vandermonde_case_available
                ),
                "availability_reason": result.availability_reason,
                "rank_lower_bound": result.rank_lower_bound,
                "lower_bound_evaluable": result.lower_bound_evaluable,
            }
            for solver in ("double_vandermonde", "baseline"):
                metric = getattr(result, solver)
                for field in _BASELINE_NATIVE_METRIC_FIELDS:
                    column = _baseline_native_metric_column(solver, field)
                    row[column] = getattr(metric, field)
            writer.writerow(
                {column: _csv_value(row[column]) for column in row}
            )


def _print_baseline_native_progress(
    completed: int,
    total: int,
    result: BaselineNativeComparisonResult,
) -> None:
    if result.double_vandermonde_case_available:
        double_status = (
            "success" if result.double_vandermonde.success else "failure"
        )
    else:
        double_status = "out_of_model"
    baseline_status = "success" if result.baseline.success else "failure"
    print(
        f"[{completed:>2}/{total}] {result.case_id}: chart="
        f"{result.chart or 'none'}, double={double_status}, "
        f"baseline={baseline_status}"
    )


@dataclass(frozen=True)
class _AblationCsvRecord:
    """One resumable CSV row for one case and one ablation variant."""

    case_id: str
    structure_class: str
    degree: int
    planted_nnz: int
    variant: str
    available: bool
    success: bool
    selected_m: int | None
    selected_n: int | None
    recovered_nnz: int | None
    polynomial_residual: float | None
    runtime_seconds: float
    rank_lower_bound: int | None
    lower_bound_evaluable: bool
    rank_gap: int | None
    certified_optimal: bool
    failure_reason: str | None


def _ablation_record(
    case: DoubleVandermondeBenchmarkCase,
    metric: DoubleVandermondeAblationVariantResult,
) -> _AblationCsvRecord:
    return _AblationCsvRecord(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        planted_nnz=case.true_nnz,
        variant=metric.variant,
        available=metric.available,
        success=metric.success,
        selected_m=metric.selected_m,
        selected_n=metric.selected_n,
        recovered_nnz=metric.recovered_nnz,
        polynomial_residual=metric.polynomial_residual,
        runtime_seconds=metric.runtime_seconds,
        rank_lower_bound=metric.rank_lower_bound,
        lower_bound_evaluable=metric.rank_lower_bound is not None,
        rank_gap=metric.rank_gap,
        certified_optimal=metric.certified_optimal,
        failure_reason=metric.failure_reason,
    )


def _write_ablation_results_csv(
    records: list[_AblationCsvRecord], path: Path
) -> None:
    columns = [field.name for field in fields(_AblationCsvRecord)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    column: _csv_value(getattr(record, column))
                    for column in columns
                }
            )


def _atomic_write_ablation_results_csv(
    records: list[_AblationCsvRecord], path: Path
) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    _write_ablation_results_csv(records, temporary_path)
    temporary_path.replace(path)


def _read_ablation_results_csv(path: Path) -> list[_AblationCsvRecord]:
    columns = [field.name for field in fields(_AblationCsvRecord)]
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != columns:
            raise ValueError(
                "Cannot resume ablation benchmark: results.csv schema "
                "does not match the current ablation result type."
            )
        rows = list(reader)
    records = []
    for row in rows:
        records.append(
            _AblationCsvRecord(
                case_id=row["case_id"],
                structure_class=row["structure_class"],
                degree=int(row["degree"]),
                planted_nnz=int(row["planted_nnz"]),
                variant=row["variant"],
                available=_parse_bool(
                    row["available"], field_name="available"
                ),
                success=_parse_bool(row["success"], field_name="success"),
                selected_m=_optional_int(row["selected_m"]),
                selected_n=_optional_int(row["selected_n"]),
                recovered_nnz=_optional_int(row["recovered_nnz"]),
                polynomial_residual=_optional_float(
                    row["polynomial_residual"]
                ),
                runtime_seconds=float(row["runtime_seconds"]),
                rank_lower_bound=_optional_int(row["rank_lower_bound"]),
                lower_bound_evaluable=_parse_bool(
                    row["lower_bound_evaluable"],
                    field_name="lower_bound_evaluable",
                ),
                rank_gap=_optional_int(row["rank_gap"]),
                certified_optimal=_parse_bool(
                    row["certified_optimal"],
                    field_name="certified_optimal",
                ),
                failure_reason=row["failure_reason"] or None,
            )
        )
    return records


def _parse_bool(value: str, *, field_name: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Invalid boolean in {field_name}: {value!r}")


def _read_results_csv(path: Path) -> list[DoubleVandermondeBenchmarkResult]:
    """Read scalar benchmark records from a resumable CSV checkpoint."""
    expected_columns = [
        field.name for field in fields(DoubleVandermondeBenchmarkResult)
    ]
    numerical_boundary_metadata_columns = {
        "noise_multiplier",
        "target_noise_norm",
        "coefficient_noise_norm",
        "clean_reference_available",
        "exact_planted_decomposition",
        "diagnostic_rank_lower_bound",
    }
    added_metadata_columns = {
        "benchmark_layer",
        "profile_id",
        "profile_code",
        "cost_class",
        "search_max_m",
        "search_max_n",
        "planted_term_count",
        "chart_compatible",
        "selected_grid_matches_matching_grid",
        "model_class",
        "solver_evaluable",
        "evaluation_denominator_class",
        "search_policy",
        "planted_a_values",
        "planted_b_values",
        "planted_c_values",
        "planted_lambda_values",
        "zero_term_index",
        *numerical_boundary_metadata_columns,
    }
    g2_metadata_columns = {
        "profile_code",
        "model_class",
        "solver_evaluable",
        "evaluation_denominator_class",
        "search_policy",
        "planted_a_values",
        "planted_b_values",
        "planted_c_values",
        "planted_lambda_values",
        "zero_term_index",
    }
    general_metadata_columns = {
        "planted_term_count",
        "chart_compatible",
        "selected_grid_matches_matching_grid",
    }
    retry_metadata_columns = {
        "initial_n_starts",
        "retry_n_starts",
        "first_stage_success",
        "retry_executed",
        "final_success",
        "first_stage_runtime_seconds",
        "retry_runtime_seconds",
    }
    previous_columns = [
        column for column in expected_columns if column not in general_metadata_columns
    ]
    legacy_columns = [
        column for column in expected_columns if column not in added_metadata_columns
    ]
    pre_retry_columns = [
        column for column in expected_columns if column not in retry_metadata_columns
    ]
    pre_retry_previous_columns = [
        column
        for column in previous_columns
        if column not in retry_metadata_columns
    ]
    pre_retry_legacy_columns = [
        column for column in legacy_columns if column not in retry_metadata_columns
    ]
    pre_g2_columns = [
        column for column in expected_columns if column not in g2_metadata_columns
    ]
    pre_numerical_boundary_columns = [
        column
        for column in expected_columns
        if column not in numerical_boundary_metadata_columns
    ]
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames not in (
            expected_columns,
            previous_columns,
            legacy_columns,
            pre_retry_columns,
            pre_retry_previous_columns,
            pre_retry_legacy_columns,
            pre_g2_columns,
            pre_numerical_boundary_columns,
        ):
            raise ValueError(
                "Cannot resume grouped benchmark: results.csv schema "
                "does not match the current result type."
            )
        rows = list(reader)

    required_ints = {
        "degree",
        "true_m",
        "true_n",
        "true_nnz",
        "successful_grid_count",
        "replicate",
    }
    optional_ints = {
        "selected_m",
        "selected_n",
        "recovered_nnz",
        "rank_lower_bound",
        "rank_gap",
        "search_max_m",
        "search_max_n",
        "planted_term_count",
        "initial_n_starts",
        "retry_n_starts",
        "profile_code",
        "zero_term_index",
        "diagnostic_rank_lower_bound",
    }
    optional_floats = {
        "moment_residual",
        "polynomial_residual",
        "node_match_error",
        "weight_match_error",
        "first_stage_runtime_seconds",
        "retry_runtime_seconds",
        "noise_multiplier",
        "target_noise_norm",
        "coefficient_noise_norm",
    }
    required_bools = {
        "success",
        "support_recovery_evaluable",
        "certified_optimal",
    }
    optional_bools = {
        "chart_compatible",
        "selected_grid_matches_matching_grid",
        "first_stage_success",
        "final_success",
        "solver_evaluable",
        "clean_reference_available",
        "exact_planted_decomposition",
    }
    parsed: list[DoubleVandermondeBenchmarkResult] = []
    for row in rows:
        values: dict[str, object] = dict(row)
        for name in required_ints:
            values[name] = int(row[name])
        for name in optional_ints:
            if name in row:
                values[name] = int(row[name]) if row[name] else None
        values["runtime_seconds"] = float(row["runtime_seconds"])
        for name in optional_floats:
            if name in row:
                values[name] = float(row[name]) if row[name] else None
        for name in required_bools:
            values[name] = _parse_bool(row[name], field_name=name)
        for name in optional_bools:
            if name in row:
                values[name] = (
                    _parse_bool(row[name], field_name=name)
                    if row[name]
                    else None
                )
        values["support_recovered"] = (
            _parse_bool(row["support_recovered"], field_name="support_recovered")
            if row["support_recovered"]
            else None
        )
        values["failure_reason"] = row["failure_reason"] or None
        if "retry_executed" in row:
            values["retry_executed"] = (
                _parse_bool(row["retry_executed"], field_name="retry_executed")
                if row["retry_executed"]
                else None
            )
        values["scale_class"] = row["scale_class"] or None
        values["benchmark_layer"] = row.get("benchmark_layer") or None
        values["profile_id"] = row.get("profile_id") or None
        values["cost_class"] = row.get("cost_class") or None
        values["model_class"] = row.get("model_class") or None
        values["evaluation_denominator_class"] = (
            row.get("evaluation_denominator_class") or None
        )
        values["search_policy"] = row.get("search_policy") or None
        for name in (
            "planted_a_values",
            "planted_b_values",
            "planted_c_values",
            "planted_lambda_values",
        ):
            if name in row:
                values[name] = (
                    tuple(float(item) for item in json.loads(row[name]))
                    if row[name]
                    else None
                )
        parsed.append(DoubleVandermondeBenchmarkResult(**values))
    return parsed


_RESUME_CONFIG_KEYS = (
    "benchmark",
    "case_count",
    "global_seed",
    "max_m",
    "max_n",
    "n_starts",
    "initial_n_starts",
    "retry_n_starts",
    "optimizer_gtol",
    "catalecticant_guided_pruning",
    "adaptive_multistart",
    "limit",
    "residual_tol",
    "search_bound_policy",
    "solver_seed_policy",
    "case_filter_type",
    "case_id_hash",
    "case_timeout_seconds",
    "execution_scope",
    "planned_total",
)


def _validate_resume_config(config: dict[str, object], path: Path) -> None:
    """Reject a resume when any result-defining setting has changed."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        stored = json.load(handle)
    mismatches = []
    for key in _RESUME_CONFIG_KEYS:
        stored_value = stored.get(key)
        if (
            key in {"adaptive_multistart", "catalecticant_guided_pruning"}
            and key not in stored
        ):
            stored_value = False
        if key == "search_bound_policy" and key not in stored:
            stored_value = "global"
        if key == "optimizer_gtol" and key not in stored:
            stored_value = 1e-8
        if key == "initial_n_starts" and key not in stored:
            stored_value = stored.get("n_starts")
        if key == "retry_n_starts" and key not in stored:
            stored_value = None
        if stored_value != config.get(key):
            mismatches.append(key)
    if mismatches:
        joined = ", ".join(mismatches)
        raise ValueError(
            "Cannot resume grouped benchmark: configuration mismatch "
            f"for {joined}."
        )


def _read_case_ids(path: Path) -> list[str]:
    """Read unique case IDs from a line-oriented pilot manifest."""
    case_ids = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            case_id = raw_line.strip()
            if not case_id or case_id.startswith("#"):
                continue
            if case_id in seen:
                raise ValueError(
                    f"Duplicate case_id {case_id!r} in {path} "
                    f"at line {line_number}."
                )
            seen.add(case_id)
            case_ids.append(case_id)
    if not case_ids:
        raise ValueError(f"Case ID file {path} contains no case IDs.")
    return case_ids


def _select_cases_by_id(
    full_manifest: Sequence[DoubleVandermondeBenchmarkCase],
    requested_case_ids: Sequence[str],
    *,
    benchmark_name: str = "structured_large_v1",
) -> list[DoubleVandermondeBenchmarkCase]:
    """Select requested cases while preserving official manifest order."""
    manifest_ids = {case.case_id for case in full_manifest}
    unknown = sorted(set(requested_case_ids) - manifest_ids)
    if unknown:
        raise ValueError(
            f"Unknown case_id(s) for {benchmark_name}: "
            + ", ".join(repr(case_id) for case_id in unknown)
        )
    requested = set(requested_case_ids)
    return [case for case in full_manifest if case.case_id in requested]


def _case_id_hash(cases: Sequence[DoubleVandermondeBenchmarkCase]) -> str:
    """Return a stable SHA-256 identity for canonically ordered cases."""
    payload = "\n".join(case.case_id for case in cases).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_ABLATION_RESUME_CONFIG_KEYS = (
    *_RESUME_CONFIG_KEYS,
    "workers",
    "variants",
    "full_n_starts",
    "single_start_n_starts",
    "fixed_m",
    "fixed_n",
    "no_pruning_available",
)


def _validate_ablation_resume_config(
    config: dict[str, object], path: Path
) -> None:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        stored = json.load(handle)
    mismatches = []
    for key in _ABLATION_RESUME_CONFIG_KEYS:
        stored_value = stored.get(key)
        if key == "adaptive_multistart" and key not in stored:
            stored_value = False
        if key == "optimizer_gtol" and key not in stored:
            stored_value = 1e-8
        if key == "initial_n_starts" and key not in stored:
            stored_value = stored.get("n_starts")
        if key == "retry_n_starts" and key not in stored:
            stored_value = None
        if stored_value != config.get(key):
            mismatches.append(key)
    if mismatches:
        raise ValueError(
            "Cannot resume ablation benchmark: configuration mismatch for "
            f"{', '.join(mismatches)}."
        )


def _validate_completed_results(
    results: list[DoubleVandermondeBenchmarkResult],
    cases: list[DoubleVandermondeBenchmarkCase],
) -> dict[str, DoubleVandermondeBenchmarkResult]:
    """Validate completed IDs and planted metadata before skipping them."""
    manifest = {case.case_id: case for case in cases}
    completed: dict[str, DoubleVandermondeBenchmarkResult] = {}
    for result in results:
        if result.case_id in completed:
            raise ValueError(
                "Cannot resume grouped benchmark: duplicate case_id "
                f"{result.case_id!r} in results.csv."
            )
        case = manifest.get(result.case_id)
        if case is None:
            raise ValueError(
                "Cannot resume grouped benchmark: unknown case_id "
                f"{result.case_id!r} in results.csv."
            )
        result_metadata = (
            result.degree,
            result.structure_class,
            result.true_m,
            result.true_n,
            result.true_nnz,
            result.difficulty_class,
            result.replicate,
            result.scale_class,
            result.benchmark_layer,
            result.profile_id,
            result.cost_class,
            result.search_max_m,
            result.search_max_n,
            result.planted_term_count,
            result.chart_compatible,
            result.profile_code,
            result.model_class,
            result.solver_evaluable,
            result.evaluation_denominator_class,
            result.search_policy,
            result.planted_a_values,
            result.planted_b_values,
            result.planted_c_values,
            result.planted_lambda_values,
            result.zero_term_index,
            result.noise_multiplier,
            result.target_noise_norm,
            result.coefficient_noise_norm,
            result.clean_reference_available,
            result.exact_planted_decomposition,
        )
        case_metadata = (
            case.degree,
            case.structure_class,
            case.true_m,
            case.true_n,
            case.true_nnz,
            case.difficulty_class,
            case.replicate,
            case.scale_class,
            case.benchmark_layer,
            case.profile_id,
            case.cost_class,
            case.search_max_m,
            case.search_max_n,
            case.planted_term_count,
            case.chart_compatible,
            case.profile_code,
            case.model_class,
            case.solver_evaluable,
            case.evaluation_denominator_class,
            case.search_policy,
            case.planted_a_values,
            case.planted_b_values,
            case.planted_c_values,
            case.planted_lambda_values,
            case.zero_term_index,
            case.noise_multiplier,
            case.target_noise_norm,
            case.coefficient_noise_norm,
            case.clean_reference_available,
            case.exact_planted_decomposition,
        )
        if result_metadata != case_metadata:
            raise ValueError(
                "Cannot resume grouped benchmark: manifest metadata "
                f"mismatch for {result.case_id!r}."
            )
        completed[result.case_id] = result
    return completed


def _validate_completed_comparison_results(
    results: list[DoubleVandermondeBaselineComparisonResult],
    cases: list[DoubleVandermondeBenchmarkCase],
) -> dict[str, DoubleVandermondeBaselineComparisonResult]:
    """Validate comparison checkpoints before treating cases as completed."""
    manifest = {case.case_id: case for case in cases}
    completed: dict[str, DoubleVandermondeBaselineComparisonResult] = {}
    for result in results:
        if result.case_id in completed:
            raise ValueError(
                "Cannot resume comparison benchmark: duplicate case_id "
                f"{result.case_id!r} in results.csv."
            )
        case = manifest.get(result.case_id)
        if case is None:
            raise ValueError(
                "Cannot resume comparison benchmark: unknown case_id "
                f"{result.case_id!r} in results.csv."
            )
        if (
            result.degree,
            result.structure_class,
            result.planted_nnz,
        ) != (case.degree, case.structure_class, case.true_nnz):
            raise ValueError(
                "Cannot resume comparison benchmark: manifest metadata "
                f"mismatch for {result.case_id!r}."
            )
        completed[result.case_id] = result
    return completed


def _run_resumable_comparison_benchmark(
    cases: list[DoubleVandermondeBenchmarkCase],
    *,
    results_path: Path,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
) -> list[DoubleVandermondeBaselineComparisonResult]:
    """Run both solvers serially and atomically checkpoint every case."""
    existing_results = (
        _read_comparison_results_csv(results_path)
        if results_path.exists()
        else []
    )
    completed = _validate_completed_comparison_results(existing_results, cases)
    if completed:
        print(
            f"Resuming with {len(completed)}/{len(cases)} cases already "
            "completed (successes and failures are both skipped)."
        )
    ordered_results = [
        completed[case.case_id]
        for case in cases
        if case.case_id in completed
    ]
    _atomic_write_comparison_results_csv(ordered_results, results_path)

    for case in cases:
        if case.case_id in completed:
            continue
        case_results = run_double_vandermonde_baseline_comparison(
            [case],
            max_m=max_m,
            max_n=max_n,
            n_starts=n_starts,
            residual_tol=residual_tol,
        )
        if len(case_results) != 1:
            raise RuntimeError(
                "Comparison runner must return exactly one result per case."
            )
        result = case_results[0]
        _validate_completed_comparison_results([result], [case])
        completed[case.case_id] = result
        ordered_results = [
            completed[manifest_case.case_id]
            for manifest_case in cases
            if manifest_case.case_id in completed
        ]
        _atomic_write_comparison_results_csv(ordered_results, results_path)
        double_status = (
            "success" if result.double_vandermonde.success else "failure"
        )
        baseline_status = "success" if result.baseline.success else "failure"
        combined_runtime = (
            result.double_vandermonde.runtime_seconds
            + result.baseline.runtime_seconds
        )
        print(
            f"[{len(completed):>2}/{len(cases)}] {case.case_id}: "
            "double="
            f"{double_status}/rank={result.double_vandermonde.recovered_rank}, "
            f"baseline={baseline_status}/rank={result.baseline.recovered_rank}, "
            f"runtime={combined_runtime:.3f}s"
        )

    return [completed[case.case_id] for case in cases]


def _scale_stress_runtime_statistics(
    records: Sequence[_ScaleStressV1ResultRecord],
) -> dict[str, float | None]:
    """Summarize solver-attempt runtimes, excluding infrastructure outcomes."""

    runtimes = np.asarray(
        [
            record.runtime_seconds
            for record in records
            if record.outcome_class in _SCALE_STRESS_SOLVER_OUTCOMES
        ],
        dtype=float,
    )
    if runtimes.size == 0:
        return {
            "runtime_p50": None,
            "runtime_p90": None,
            "runtime_p95": None,
            "runtime_max": None,
        }
    return {
        "runtime_p50": float(np.percentile(runtimes, 50)),
        "runtime_p90": float(np.percentile(runtimes, 90)),
        "runtime_p95": float(np.percentile(runtimes, 95)),
        "runtime_max": float(np.max(runtimes)),
    }


def _scale_stress_outcome_statistics(
    records: Sequence[_ScaleStressV1ResultRecord],
) -> dict[str, object]:
    """Return denominator-safe outcome counts and runtime statistics."""

    outcome_counts = Counter(record.outcome_class for record in records)
    attempted_count = len(records)
    completed_solver_count = sum(
        outcome_counts[outcome]
        for outcome in ("success", "solver_failure", "numerical_failure")
    )
    statistics: dict[str, object] = {
        "attempted_count": attempted_count,
        "success_count": outcome_counts["success"],
        "solver_failure_count": outcome_counts["solver_failure"],
        "numerical_failure_count": outcome_counts["numerical_failure"],
        "case_timeout_count": outcome_counts["case_timeout"],
        "runner_error_count": outcome_counts["runner_error"],
        "success_rate_attempted": (
            outcome_counts["success"] / attempted_count
            if attempted_count
            else None
        ),
        "completed_solver_count": completed_solver_count,
        "success_rate_completed_solver": (
            outcome_counts["success"] / completed_solver_count
            if completed_solver_count
            else None
        ),
    }
    statistics.update(_scale_stress_runtime_statistics(records))
    return statistics


def _scale_stress_level_summary(
    planned_cases: Sequence[DoubleVandermondeBenchmarkCase],
    selected_ids: set[str],
    records: Sequence[_ScaleStressV1ResultRecord],
    skipped_ids: set[str],
    *,
    execution_scope: str,
) -> dict[str, object]:
    """Build one profile/level summary with planned and attempted semantics."""

    planned_ids = {case.case_id for case in planned_cases}
    selected_count = len(planned_ids & selected_ids)
    attempted = [record for record in records if record.case_id in planned_ids]
    skipped_count = len(planned_ids & skipped_ids)
    if skipped_count == len(planned_cases):
        execution_status = "skipped_due_to_stopping_rule"
    elif selected_count == 0 and execution_scope == "subset":
        execution_status = "not_selected"
    elif len(attempted) == selected_count:
        execution_status = (
            "completed" if execution_scope == "full" else "completed_subset"
        )
    else:
        execution_status = "in_progress"
    summary: dict[str, object] = {
        "profile_id": planned_cases[0].profile_id,
        "scale_level": planned_cases[0].scale_level,
        "level_code": planned_cases[0].level_code,
        "planned_count": len(planned_cases),
        "selected_count": selected_count,
        "skipped_count": skipped_count,
        "execution_status": execution_status,
    }
    summary.update(_scale_stress_outcome_statistics(attempted))
    return summary


def _scale_stress_group_summaries(
    full_manifest: Sequence[DoubleVandermondeBenchmarkCase],
    selected_ids: set[str],
    records: Sequence[_ScaleStressV1ResultRecord],
    skipped_ids: set[str],
    *,
    attribute: str,
) -> list[dict[str, object]]:
    """Summarize profile or difficulty groups in manifest order."""

    group_values = list(
        dict.fromkeys(getattr(case, attribute) for case in full_manifest)
    )
    summaries = []
    for value in group_values:
        planned = [
            case for case in full_manifest if getattr(case, attribute) == value
        ]
        planned_ids = {case.case_id for case in planned}
        attempted = [record for record in records if record.case_id in planned_ids]
        summary: dict[str, object] = {
            attribute: value,
            "planned_count": len(planned),
            "selected_count": len(planned_ids & selected_ids),
            "skipped_count": len(planned_ids & skipped_ids),
        }
        summary.update(_scale_stress_outcome_statistics(attempted))
        summaries.append(summary)
    return summaries


def _scale_stress_summary(
    full_manifest: Sequence[DoubleVandermondeBenchmarkCase],
    selected_ids: set[str],
    records: Sequence[_ScaleStressV1ResultRecord],
    skipped_ids: set[str],
    stopping_events: Sequence[dict[str, object]],
    *,
    execution_scope: str,
    execution_status: str | None = None,
) -> dict[str, object]:
    """Build the auditable suite summary from manifest, results, and skips."""

    groups: list[list[DoubleVandermondeBenchmarkCase]] = []
    for case in full_manifest:
        if (
            not groups
            or groups[-1][0].profile_id != case.profile_id
            or groups[-1][0].level_code != case.level_code
        ):
            groups.append([])
        groups[-1].append(case)
    levels = [
        _scale_stress_level_summary(
            group,
            selected_ids,
            records,
            skipped_ids,
            execution_scope=execution_scope,
        )
        for group in groups
    ]
    attempted_total = len(records)
    skipped_total = len(skipped_ids)
    if execution_status is None:
        if execution_scope == "full":
            execution_status = (
                "completed"
                if attempted_total + skipped_total == len(full_manifest)
                else "in_progress"
            )
        else:
            execution_status = (
                "completed_subset"
                if attempted_total == len(selected_ids)
                else "in_progress"
            )
    skipped_cases = [
        {
            "case_id": case.case_id,
            "profile_id": case.profile_id,
            "scale_level": case.scale_level,
            "reason": "skipped_due_to_stopping_rule",
            "stopping_reason": next(
                (
                    event["reason"]
                    for event in reversed(stopping_events)
                    if event["profile_id"] == case.profile_id
                ),
                None,
            ),
        }
        for case in full_manifest
        if case.case_id in skipped_ids
    ]
    return {
        "benchmark": "scale-stress-v1",
        "profile_execution_modes": dict(
            _SCALE_STRESS_V1_PROFILE_EXECUTION_MODES
        ),
        "execution_scope": execution_scope,
        "execution_status": execution_status,
        "planned_total": len(full_manifest),
        "selected_total": len(selected_ids),
        "attempted_total": attempted_total,
        "skipped_total": skipped_total,
        "levels": levels,
        "profiles": _scale_stress_group_summaries(
            full_manifest,
            selected_ids,
            records,
            skipped_ids,
            attribute="profile_id",
        ),
        "difficulties": _scale_stress_group_summaries(
            full_manifest,
            selected_ids,
            records,
            skipped_ids,
            attribute="difficulty_class",
        ),
        "stopping_events": list(stopping_events),
        "skipped_cases": skipped_cases,
        **_scale_stress_outcome_statistics(records),
    }


def _scale_stress_stopping_reason(
    level_cases: Sequence[DoubleVandermondeBenchmarkCase],
    level_records: Sequence[_ScaleStressV1ResultRecord],
    previous_level_records: Sequence[_ScaleStressV1ResultRecord] | None,
) -> str | None:
    """Evaluate compute-budget stopping only after one full level completes."""

    normal_count = sum(
        case.difficulty_class == "normal" for case in level_cases
    )
    normal_records = [
        record
        for record in level_records
        if record.difficulty == "normal"
        and record.outcome_class in _SCALE_STRESS_SOLVER_OUTCOMES
    ]
    timeout_count = sum(
        record.outcome_class == "case_timeout" for record in normal_records
    )
    if normal_count >= 3:
        if timeout_count >= 2:
            return "at_least_two_normal_case_timeouts"
        runtime = _scale_stress_runtime_statistics(normal_records)["runtime_p50"]
        if runtime is not None and runtime >= 480.0:
            return "normal_runtime_p50_at_least_480_seconds"
        all_normal_outcomes = [
            record.outcome_class
            for record in level_records
            if record.difficulty == "normal"
        ]
        if all_normal_outcomes and all(
            outcome in {"numerical_failure", "case_timeout"}
            for outcome in all_normal_outcomes
        ):
            return "all_normal_numerical_failure_or_timeout"
    elif normal_count == 2 and len(normal_records) == 2:
        non_timeout_runtimes = [
            record.runtime_seconds
            for record in normal_records
            if record.outcome_class != "case_timeout"
        ]
        if timeout_count == 2:
            return "both_normal_cases_timed_out"
        if (
            timeout_count == 1
            and non_timeout_runtimes
            and non_timeout_runtimes[0] >= 480.0
        ):
            return "one_timeout_other_runtime_at_least_480_seconds"
        if timeout_count == 0 and all(
            record.runtime_seconds >= 480.0 for record in normal_records
        ):
            return "both_normal_runtimes_at_least_480_seconds"

    if previous_level_records is not None:
        previous_successes = sum(
            record.outcome_class == "success" for record in previous_level_records
        )
        current_successes = sum(
            record.outcome_class == "success" for record in level_records
        )
        numerical_or_timeout = sum(
            record.outcome_class in {"numerical_failure", "case_timeout"}
            for record in (*previous_level_records, *level_records)
        )
        if (
            previous_successes == 0
            and current_successes == 0
            and numerical_or_timeout >= 2
        ):
            return "two_zero_success_levels_with_numerical_or_timeout_outcomes"
    return None


def _run_scale_stress_v1_benchmark(
    cases: Sequence[DoubleVandermondeBenchmarkCase],
    *,
    full_manifest: Sequence[DoubleVandermondeBenchmarkCase],
    results_path: Path,
    summary_path: Path,
    execution_scope: str,
    workers: int,
    n_starts: int,
    residual_tol: float,
    optimizer_gtol: float,
    adaptive_multistart: bool,
    catalecticant_guided_pruning: bool,
    case_timeout_seconds: float,
    fixed_case_runner: Callable[..., DoubleVandermondeBenchmarkResult] | None = None,
    timeout_process_target: Callable[..., None] | None = None,
) -> tuple[list[_ScaleStressV1ResultRecord], dict[str, object]]:
    """Run scale stress with per-profile level barriers and resumable stopping."""

    if execution_scope not in {"full", "subset"}:
        raise ValueError("execution_scope must be 'full' or 'subset'")
    if n_starts != 8:
        raise ValueError("scale-stress-v1 requires fixed n_starts=8")
    selected_ids = {case.case_id for case in cases}
    manifest_ids = {case.case_id for case in full_manifest}
    if len(manifest_ids) != len(full_manifest):
        raise ValueError("scale-stress-v1 manifest contains duplicate case IDs")
    if not selected_ids <= manifest_ids:
        raise ValueError("scale-stress-v1 selection is not a manifest subset")
    existing = (
        _read_scale_stress_results_csv(results_path) if results_path.exists() else []
    )
    if len({record.case_id for record in existing}) != len(existing):
        raise ValueError("scale-stress-v1 checkpoint contains duplicate case IDs")
    unknown_existing = {record.case_id for record in existing} - selected_ids
    if unknown_existing:
        raise ValueError(
            "scale-stress-v1 checkpoint contains cases outside this execution scope"
        )
    manifest_by_id = {case.case_id: case for case in full_manifest}
    for record in existing:
        case = manifest_by_id[record.case_id]
        expected_metadata = (
            case.profile_id,
            case.profile_code,
            case.scale_level,
            case.level_code,
            case.degree,
            case.true_nnz,
            case.true_m,
            case.true_n,
            case.search_max_m,
            case.search_max_n,
            case.difficulty_class,
            case.difficulty_code,
            case.replicate,
            case.case_seed,
            case.planted_seed,
            case.node_seed,
            case.support_seed,
            case.weight_seed,
        )
        recorded_metadata = (
            record.profile_id,
            record.profile_code,
            record.scale_level,
            record.level_code,
            record.degree,
            record.planted_nnz,
            record.planted_m,
            record.planted_n,
            record.search_max_m,
            record.search_max_n,
            record.difficulty,
            record.difficulty_code,
            record.replicate,
            record.case_seed,
            record.planted_seed,
            record.node_seed,
            record.support_seed,
            record.weight_seed,
        )
        if recorded_metadata != expected_metadata:
            raise ValueError(
                "scale-stress-v1 checkpoint metadata does not match the "
                f"manifest for {record.case_id!r}"
            )
        if record.outcome_class not in (
            _SCALE_STRESS_SOLVER_OUTCOMES | {"runner_error"}
        ):
            raise ValueError(
                "scale-stress-v1 checkpoint contains an unknown outcome "
                f"for {record.case_id!r}"
            )
    completed = {record.case_id: record for record in existing}
    canonical_index = {
        case.case_id: index for index, case in enumerate(full_manifest)
    }
    skipped_ids: set[str] = set()
    stopping_events: list[dict[str, object]] = []
    active_fixed_case_runner = fixed_case_runner or _run_fixed_case_with_timeout

    def ordered_records() -> list[_ScaleStressV1ResultRecord]:
        return sorted(
            completed.values(),
            key=lambda record: canonical_index[record.case_id],
        )

    def write_summary(*, status: str | None = None) -> dict[str, object]:
        summary = _scale_stress_summary(
            full_manifest,
            selected_ids,
            ordered_records(),
            skipped_ids,
            stopping_events,
            execution_scope=execution_scope,
            execution_status=status,
        )
        _atomic_write_json(summary, summary_path)
        return summary

    def checkpoint(
        case: DoubleVandermondeBenchmarkCase,
        result: DoubleVandermondeBenchmarkResult,
    ) -> None:
        record = _scale_stress_result_record(case, result)
        completed[case.case_id] = record
        _atomic_write_scale_stress_results_csv(ordered_records(), results_path)
        _print_progress(len(completed), len(cases), case, result)

    groups: list[list[DoubleVandermondeBenchmarkCase]] = []
    for case in full_manifest:
        if (
            not groups
            or groups[-1][0].profile_id != case.profile_id
            or groups[-1][0].level_code != case.level_code
        ):
            groups.append([])
        groups[-1].append(case)

    previous_by_profile: dict[str, list[_ScaleStressV1ResultRecord]] = {}
    stopped_profiles: set[str] = set()
    for group_index, planned_level in enumerate(groups):
        profile_id = str(planned_level[0].profile_id)
        if execution_scope == "full" and profile_id in stopped_profiles:
            conflict = [
                case.case_id
                for case in planned_level
                if case.case_id in completed
            ]
            if conflict:
                raise ValueError(
                    "Completed checkpoint rows exist above a recomputed "
                    f"stopping boundary: {conflict}"
                )
            skipped_ids.update(case.case_id for case in planned_level)
            write_summary()
            continue

        selected_level = [
            case for case in planned_level if case.case_id in selected_ids
        ]
        pending_level = [
            case for case in selected_level if case.case_id not in completed
        ]
        if pending_level:
            level_workers = min(workers, len(pending_level))
            with ThreadPoolExecutor(max_workers=level_workers) as executor:
                submitted = {
                    executor.submit(
                        active_fixed_case_runner,
                        case,
                        int(case.search_max_m),
                        int(case.search_max_n),
                        n_starts,
                        residual_tol,
                        adaptive_multistart,
                        catalecticant_guided_pruning,
                        optimizer_gtol,
                        case_timeout_seconds,
                        process_target=_scale_stress_v1_process_target(
                            case,
                            override=timeout_process_target,
                        ),
                    ): (case, time.perf_counter())
                    for case in pending_level
                }
                for future in as_completed(submitted):
                    case, started = submitted[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = _parallel_worker_failure_result(
                            case,
                            error,
                            time.perf_counter() - started,
                        )
                    checkpoint(case, result)
        _atomic_write_scale_stress_results_csv(ordered_records(), results_path)

        if execution_scope == "subset":
            write_summary()
            continue
        level_records = [completed[case.case_id] for case in planned_level]
        runner_error_count = sum(
            record.outcome_class == "runner_error" for record in level_records
        )
        if runner_error_count >= 2:
            stopping_events.append(
                {
                    "profile_id": profile_id,
                    "scale_level": planned_level[0].scale_level,
                    "reason": "infrastructure_halt_runner_error_count_at_least_2",
                }
            )
            write_summary(status="infrastructure_halt")
            raise RuntimeError(
                "scale-stress-v1 infrastructure halt: current level has at "
                "least two runner_error outcomes"
            )
        stopping_reason = _scale_stress_stopping_reason(
            planned_level,
            level_records,
            previous_by_profile.get(profile_id),
        )
        previous_by_profile[profile_id] = level_records
        if stopping_reason is not None:
            stopped_profiles.add(profile_id)
            stopping_events.append(
                {
                    "profile_id": profile_id,
                    "scale_level": planned_level[0].scale_level,
                    "reason": stopping_reason,
                }
            )
        write_summary()

    summary = write_summary()
    return ordered_records(), summary


def _validate_completed_ablation_records(
    records: list[_AblationCsvRecord],
    cases: list[DoubleVandermondeBenchmarkCase],
) -> dict[tuple[str, str], _AblationCsvRecord]:
    """Validate item-level ablation checkpoints before skipping work."""
    manifest = {case.case_id: case for case in cases}
    completed: dict[tuple[str, str], _AblationCsvRecord] = {}
    bounds_by_case: dict[str, tuple[bool, int | None]] = {}
    for record in records:
        key = (record.case_id, record.variant)
        if key in completed:
            raise ValueError(
                "Cannot resume ablation benchmark: duplicate case/variant "
                f"{key!r} in results.csv."
            )
        case = manifest.get(record.case_id)
        if case is None:
            raise ValueError(
                "Cannot resume ablation benchmark: unknown case_id "
                f"{record.case_id!r} in results.csv."
            )
        if record.variant not in ABLATION_VARIANTS:
            raise ValueError(
                "Cannot resume ablation benchmark: unknown variant "
                f"{record.variant!r}."
            )
        if (
            record.degree,
            record.structure_class,
            record.planted_nnz,
        ) != (case.degree, case.structure_class, case.true_nnz):
            raise ValueError(
                "Cannot resume ablation benchmark: manifest metadata "
                f"mismatch for {key!r}."
            )
        bound_state = (
            record.lower_bound_evaluable,
            record.rank_lower_bound,
        )
        if record.lower_bound_evaluable != (record.rank_lower_bound is not None):
            raise ValueError(
                "Cannot resume ablation benchmark: inconsistent lower-bound "
                f"fields for {key!r}."
            )
        previous_bound = bounds_by_case.setdefault(record.case_id, bound_state)
        if previous_bound != bound_state:
            raise ValueError(
                "Cannot resume ablation benchmark: variants disagree on the "
                f"shared lower bound for {record.case_id!r}."
            )
        completed[key] = record
    return completed


def _ordered_ablation_records(
    cases: list[DoubleVandermondeBenchmarkCase],
    completed: dict[tuple[str, str], _AblationCsvRecord],
) -> list[_AblationCsvRecord]:
    return [
        completed[(case.case_id, variant)]
        for case in cases
        for variant in ABLATION_VARIANTS
        if (case.case_id, variant) in completed
    ]


def _run_resumable_ablation_benchmark(
    cases: list[DoubleVandermondeBenchmarkCase],
    *,
    results_path: Path,
    max_m: int,
    max_n: int,
    full_n_starts: int,
    fixed_m: int,
    fixed_n: int,
    residual_tol: float,
) -> list[_AblationCsvRecord]:
    """Run only missing case/variant pairs and checkpoint every item."""
    existing = (
        _read_ablation_results_csv(results_path)
        if results_path.exists()
        else []
    )
    completed = _validate_completed_ablation_records(existing, cases)
    total_items = len(cases) * len(ABLATION_VARIANTS)
    if completed:
        print(
            f"Resuming with {len(completed)}/{total_items} case/variant "
            "items already completed (successes, failures, and unavailable "
            "items are skipped)."
        )
    _atomic_write_ablation_results_csv(
        _ordered_ablation_records(cases, completed), results_path
    )

    for case in cases:
        case_records = [
            record
            for (case_id, _), record in completed.items()
            if case_id == case.case_id
        ]
        if case_records:
            rank_lower_bound = case_records[0].rank_lower_bound
        else:
            rank_lower_bound = (
                compute_double_vandermonde_ablation_rank_lower_bound(case)
            )
        for variant in ABLATION_VARIANTS:
            key = (case.case_id, variant)
            if key in completed:
                continue
            metric = benchmark_double_vandermonde_ablation_variant(
                case,
                variant,
                rank_lower_bound=rank_lower_bound,
                max_m=max_m,
                max_n=max_n,
                full_n_starts=full_n_starts,
                fixed_m=fixed_m,
                fixed_n=fixed_n,
                residual_tol=residual_tol,
            )
            record = _ablation_record(case, metric)
            _validate_completed_ablation_records([record], [case])
            completed[key] = record
            ordered = _ordered_ablation_records(cases, completed)
            _atomic_write_ablation_results_csv(ordered, results_path)
            status = (
                "unavailable"
                if not record.available
                else ("success" if record.success else "failure")
            )
            print(
                f"[{len(completed):>3}/{total_items}] {case.case_id}/"
                f"{variant}: {status}, nnz={record.recovered_nnz}, "
                f"runtime={record.runtime_seconds:.3f}s"
            )
    return _ordered_ablation_records(cases, completed)


def _ablation_records_for_summary(
    cases: list[DoubleVandermondeBenchmarkCase],
    records: list[_AblationCsvRecord],
) -> list[DoubleVandermondeAblationResult]:
    completed = _validate_completed_ablation_records(records, cases)
    results = []
    for case in cases:
        variant_records = [
            completed[(case.case_id, variant)] for variant in ABLATION_VARIANTS
        ]
        metrics = tuple(
            DoubleVandermondeAblationVariantResult(
                variant=record.variant,
                available=record.available,
                success=record.success,
                recovered_nnz=record.recovered_nnz,
                selected_m=record.selected_m,
                selected_n=record.selected_n,
                polynomial_residual=record.polynomial_residual,
                runtime_seconds=record.runtime_seconds,
                rank_lower_bound=record.rank_lower_bound,
                rank_gap=record.rank_gap,
                certified_optimal=record.certified_optimal,
                failure_reason=record.failure_reason,
            )
            for record in variant_records
        )
        first = variant_records[0]
        results.append(
            DoubleVandermondeAblationResult(
                case_id=case.case_id,
                structure_class=case.structure_class,
                degree=case.degree,
                planted_nnz=case.true_nnz,
                rank_lower_bound=first.rank_lower_bound,
                lower_bound_evaluable=first.lower_bound_evaluable,
                variants=metrics,
            )
        )
    return results


def _run_stability_case_worker(
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool = False,
    catalecticant_guided_pruning: bool = False,
    optimizer_gtol: float = 1e-8,
    fixed_grid: bool = False,
) -> DoubleVandermondeBenchmarkResult:
    """Compute one case without performing any cross-process file writes."""
    benchmark_kwargs = {}
    if catalecticant_guided_pruning:
        benchmark_kwargs["catalecticant_guided_pruning"] = True
    if adaptive_multistart:
        benchmark_kwargs["adaptive_multistart"] = True
    if optimizer_gtol != 1e-8:
        benchmark_kwargs["optimizer_gtol"] = optimizer_gtol
    return benchmark_double_vandermonde_case(
        case,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        residual_tol=residual_tol,
        fixed_grid=fixed_grid,
        **benchmark_kwargs,
    )


def _run_general_waring_retry_case_worker(
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    retry_n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool = False,
    catalecticant_guided_pruning: bool = False,
    optimizer_gtol: float = 1e-8,
) -> DoubleVandermondeBenchmarkResult:
    """Compute one failure-retry case without writing shared files."""
    return benchmark_general_waring_case_with_retry(
        case,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        retry_n_starts=retry_n_starts,
        residual_tol=residual_tol,
        adaptive_multistart=adaptive_multistart,
        catalecticant_guided_pruning=catalecticant_guided_pruning,
        optimizer_gtol=optimizer_gtol,
    )


def _parallel_worker_failure_result(
    case: DoubleVandermondeBenchmarkCase,
    error: Exception,
    runtime_seconds: float,
) -> DoubleVandermondeBenchmarkResult:
    """Isolate an unexpected process-worker failure to its submitted case."""
    reason = f"{type(error).__name__}: {error}"
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=None,
        selected_n=None,
        recovered_nnz=None,
        success=False,
        moment_residual=None,
        polynomial_residual=None,
        runtime_seconds=runtime_seconds,
        successful_grid_count=0,
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message="The parallel benchmark worker raised an exception.",
        failure_reason=reason,
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
    )


def _case_timeout_failure_result(
    case: DoubleVandermondeBenchmarkCase,
    timeout_seconds: float,
    runtime_seconds: float,
) -> DoubleVandermondeBenchmarkResult:
    """Return a normal-schema failure for one terminated benchmark case."""
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=None,
        selected_n=None,
        recovered_nnz=None,
        success=False,
        moment_residual=None,
        polynomial_residual=None,
        runtime_seconds=runtime_seconds,
        successful_grid_count=0,
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message=(
            "case exceeded wall-clock timeout of "
            f"{timeout_seconds:g} seconds"
        ),
        failure_reason="case_timeout",
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
        initial_n_starts=None,
        retry_n_starts=None,
        first_stage_success=None,
        retry_executed=None,
        final_success=False,
        first_stage_runtime_seconds=None,
        retry_runtime_seconds=None,
    )


def _timed_staged_case_process_entry(
    result_queue: Any,
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    retry_n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool,
    catalecticant_guided_pruning: bool,
    optimizer_gtol: float,
) -> None:
    """Execute one complete staged case inside a killable subprocess."""
    try:
        result = _run_general_waring_retry_case_worker(
            case,
            max_m,
            max_n,
            n_starts,
            retry_n_starts,
            residual_tol,
            adaptive_multistart,
            catalecticant_guided_pruning,
            optimizer_gtol,
        )
        result_queue.put(("completed", result))
    except BaseException as error:
        result_queue.put(
            ("worker_error", type(error).__name__, str(error))
        )


def _run_staged_case_with_timeout(
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    retry_n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool,
    catalecticant_guided_pruning: bool,
    optimizer_gtol: float,
    timeout_seconds: float,
    *,
    process_target: Callable[..., None] | None = None,
) -> DoubleVandermondeBenchmarkResult:
    """Run one complete staged case and terminate its process on timeout."""
    context = mp.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    target = process_target or _timed_staged_case_process_entry
    process = context.Process(
        target=target,
        args=(
            result_queue,
            case,
            max_m,
            max_n,
            n_starts,
            retry_n_starts,
            residual_tol,
            adaptive_multistart,
            catalecticant_guided_pruning,
            optimizer_gtol,
        ),
    )
    started = time.perf_counter()
    process.start()
    try:
        while True:
            remaining = timeout_seconds - (time.perf_counter() - started)
            if remaining <= 0.0:
                break
            process.join(remaining)
            if not process.is_alive():
                break
        if process.is_alive():
            elapsed = time.perf_counter() - started
            if elapsed < timeout_seconds:
                raise RuntimeError(
                    "staged case process remained alive before its "
                    "wall-clock deadline"
                )
            process.terminate()
            process.join(5.0)
            if process.is_alive():
                process.kill()
                process.join()
            elapsed = time.perf_counter() - started
            return _case_timeout_failure_result(
                case,
                timeout_seconds,
                elapsed,
            )

        try:
            outcome = result_queue.get(timeout=1.0)
        except queue.Empty:
            return _parallel_worker_failure_result(
                case,
                RuntimeError(
                    "case subprocess exited with code "
                    f"{process.exitcode} without a result"
                ),
                time.perf_counter() - started,
            )
        if outcome[0] == "completed":
            return outcome[1]
        return _parallel_worker_failure_result(
            case,
            RuntimeError(f"{outcome[1]}: {outcome[2]}"),
            time.perf_counter() - started,
        )
    finally:
        result_queue.close()
        result_queue.join_thread()
        if not process.is_alive():
            process.close()


def _timed_fixed_case_process_entry(
    result_queue: Any,
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool,
    catalecticant_guided_pruning: bool,
    optimizer_gtol: float,
) -> None:
    """Execute one fixed-start case inside a killable spawned subprocess."""

    try:
        result = _run_stability_case_worker(
            case,
            max_m,
            max_n,
            n_starts,
            residual_tol,
            adaptive_multistart,
            catalecticant_guided_pruning,
            optimizer_gtol,
        )
        result_queue.put(("completed", result))
    except BaseException as error:
        result_queue.put(("worker_error", type(error).__name__, str(error)))


def _timed_scale_stress_fixed_grid_process_entry(
    result_queue: Any,
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool,
    catalecticant_guided_pruning: bool,
    optimizer_gtol: float,
) -> None:
    """Execute one scale-stress fixed candidate grid in a subprocess."""

    try:
        result = _run_stability_case_worker(
            case,
            max_m,
            max_n,
            n_starts,
            residual_tol,
            adaptive_multistart,
            catalecticant_guided_pruning,
            optimizer_gtol,
            fixed_grid=True,
        )
        result_queue.put(("completed", result))
    except BaseException as error:
        result_queue.put(("worker_error", type(error).__name__, str(error)))


def _scale_stress_v1_process_target(
    case: DoubleVandermondeBenchmarkCase,
    *,
    override: Callable[..., None] | None = None,
) -> Callable[..., None] | None:
    """Select the profile-specific solver entry while preserving test hooks."""

    if override is not None:
        return override
    mode = _SCALE_STRESS_V1_PROFILE_EXECUTION_MODES.get(case.profile_id)
    if mode is None:
        raise ValueError(
            f"unknown scale-stress-v1 profile_id {case.profile_id!r}"
        )
    if mode == "fixed_candidate_grid":
        return _timed_scale_stress_fixed_grid_process_entry
    return None


def _run_fixed_case_with_timeout(
    case: DoubleVandermondeBenchmarkCase,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
    adaptive_multistart: bool,
    catalecticant_guided_pruning: bool,
    optimizer_gtol: float,
    timeout_seconds: float,
    *,
    process_target: Callable[..., None] | None = None,
) -> DoubleVandermondeBenchmarkResult:
    """Run one fixed-start case and terminate only after its wall-clock limit."""

    context = mp.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    target = process_target or _timed_fixed_case_process_entry
    process = context.Process(
        target=target,
        args=(
            result_queue,
            case,
            max_m,
            max_n,
            n_starts,
            residual_tol,
            adaptive_multistart,
            catalecticant_guided_pruning,
            optimizer_gtol,
        ),
    )
    started = time.perf_counter()
    process.start()
    try:
        while True:
            remaining = timeout_seconds - (time.perf_counter() - started)
            if remaining <= 0.0:
                break
            process.join(remaining)
            if not process.is_alive():
                break
        if process.is_alive():
            elapsed = time.perf_counter() - started
            if elapsed < timeout_seconds:
                raise RuntimeError(
                    "fixed-start case process remained alive before its "
                    "wall-clock deadline"
                )
            process.terminate()
            process.join(5.0)
            if process.is_alive():
                process.kill()
                process.join()
            return _case_timeout_failure_result(
                case,
                timeout_seconds,
                time.perf_counter() - started,
            )

        try:
            outcome = result_queue.get(timeout=1.0)
        except queue.Empty:
            return _parallel_worker_failure_result(
                case,
                RuntimeError(
                    "case subprocess exited with code "
                    f"{process.exitcode} without a result"
                ),
                time.perf_counter() - started,
            )
        if outcome[0] == "completed":
            return outcome[1]
        return _parallel_worker_failure_result(
            case,
            RuntimeError(f"{outcome[1]}: {outcome[2]}"),
            time.perf_counter() - started,
        )
    finally:
        result_queue.close()
        result_queue.join_thread()
        if not process.is_alive():
            process.close()


def _run_resumable_stability_benchmark(
    cases: list[DoubleVandermondeBenchmarkCase],
    *,
    results_path: Path,
    max_m: int,
    max_n: int,
    n_starts: int,
    retry_n_starts: int | None = None,
    residual_tol: float,
    optimizer_gtol: float = 1e-8,
    adaptive_multistart: bool = False,
    catalecticant_guided_pruning: bool = False,
    use_case_search_bounds: bool = False,
    workers: int = 1,
    case_timeout_seconds: float | None = None,
    executor_factory: Any = ProcessPoolExecutor,
    timeout_process_target: Callable[..., None] | None = None,
    batch_runner: (
        Callable[..., list[DoubleVandermondeBenchmarkResult]] | None
    ) = None,
    record_only_result_factory: (
        Callable[[DoubleVandermondeBenchmarkCase], DoubleVandermondeBenchmarkResult]
        | None
    ) = None,
    result_transform: (
        Callable[
            [DoubleVandermondeBenchmarkCase, DoubleVandermondeBenchmarkResult],
            DoubleVandermondeBenchmarkResult,
        ]
        | None
    ) = None,
) -> list[DoubleVandermondeBenchmarkResult]:
    """Run pending grouped cases and checkpoint after every result."""
    active_batch_runner = (
        run_double_vandermonde_stability_benchmark
        if batch_runner is None
        else batch_runner
    )
    existing_results = (
        _read_results_csv(results_path) if results_path.exists() else []
    )
    completed = _validate_completed_results(existing_results, cases)
    if completed:
        print(
            f"Resuming with {len(completed)}/{len(cases)} cases already "
            "completed (successes and failures are both skipped)."
        )
    ordered_results = [
        completed[case.case_id]
        for case in cases
        if case.case_id in completed
    ]
    _atomic_write_results_csv(ordered_results, results_path)

    pending_cases = [
        case for case in cases if case.case_id not in completed
    ]

    def case_search_bounds(
        case: DoubleVandermondeBenchmarkCase,
    ) -> tuple[int, int]:
        if not use_case_search_bounds:
            return max_m, max_n
        if case.search_max_m is None or case.search_max_n is None:
            raise ValueError(
                "Case-specific search bounds are missing for "
                f"{case.case_id!r}."
            )
        if case.search_max_m > max_m or case.search_max_n > max_n:
            raise ValueError(
                "Configured maximum search bound is smaller than case "
                f"metadata for {case.case_id!r}."
            )
        return case.search_max_m, case.search_max_n

    def checkpoint(
        case: DoubleVandermondeBenchmarkCase,
        result: DoubleVandermondeBenchmarkResult,
    ) -> None:
        """Validate, order, persist, and report one completed case."""
        nonlocal ordered_results
        if result_transform is not None:
            result = result_transform(case, result)
        _validate_completed_results([result], [case])
        completed[case.case_id] = result
        ordered_results = [
            completed[manifest_case.case_id]
            for manifest_case in cases
            if manifest_case.case_id in completed
        ]
        _atomic_write_results_csv(ordered_results, results_path)
        _print_progress(len(completed), len(cases), case, result)

    solver_pending_cases = []
    for case in pending_cases:
        if case.solver_evaluable:
            solver_pending_cases.append(case)
            continue
        if record_only_result_factory is None:
            raise ValueError(
                f"Record-only case {case.case_id!r} has no result factory."
            )
        checkpoint(case, record_only_result_factory(case))
    pending_cases = solver_pending_cases

    for case in pending_cases:
        case_search_bounds(case)

    if case_timeout_seconds is not None and pending_cases:
        if retry_n_starts is None:
            raise ValueError(
                "case_timeout_seconds requires a staged retry configuration"
            )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            submitted = {}
            for case in pending_cases:
                case_max_m, case_max_n = case_search_bounds(case)
                future = executor.submit(
                    _run_staged_case_with_timeout,
                    case,
                    case_max_m,
                    case_max_n,
                    n_starts,
                    retry_n_starts,
                    residual_tol,
                    adaptive_multistart,
                    catalecticant_guided_pruning,
                    optimizer_gtol,
                    case_timeout_seconds,
                    process_target=timeout_process_target,
                )
                submitted[future] = (case, time.perf_counter())
            for future in as_completed(submitted):
                case, started = submitted[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = _parallel_worker_failure_result(
                        case,
                        error,
                        time.perf_counter() - started,
                    )
                checkpoint(case, result)
    elif workers == 1:
        for case in pending_cases:
            benchmark_kwargs = {}
            if catalecticant_guided_pruning:
                benchmark_kwargs["catalecticant_guided_pruning"] = True
            if adaptive_multistart:
                benchmark_kwargs["adaptive_multistart"] = True
            if optimizer_gtol != 1e-8:
                benchmark_kwargs["optimizer_gtol"] = optimizer_gtol
            case_max_m, case_max_n = case_search_bounds(case)
            case_results = active_batch_runner(
                [case],
                max_m=case_max_m,
                max_n=case_max_n,
                n_starts=n_starts,
                residual_tol=residual_tol,
                **(
                    {"retry_n_starts": retry_n_starts}
                    if retry_n_starts is not None
                    else {}
                ),
                **benchmark_kwargs,
            )
            if len(case_results) != 1:
                raise RuntimeError(
                    "Batch runner must return exactly one result per case."
                )
            checkpoint(case, case_results[0])
    elif pending_cases:
        with executor_factory(max_workers=workers) as executor:
            def submit_case(case):
                case_max_m, case_max_n = case_search_bounds(case)
                if retry_n_starts is not None:
                    return executor.submit(
                        _run_general_waring_retry_case_worker,
                        case,
                        case_max_m,
                        case_max_n,
                        n_starts,
                        retry_n_starts,
                        residual_tol,
                        adaptive_multistart,
                        catalecticant_guided_pruning,
                        optimizer_gtol,
                    )
                arguments = (
                    case,
                    case_max_m,
                    case_max_n,
                    n_starts,
                    residual_tol,
                )
                if adaptive_multistart or catalecticant_guided_pruning:
                    arguments += (adaptive_multistart,)
                if catalecticant_guided_pruning:
                    arguments += (True,)
                if optimizer_gtol != 1e-8:
                    if not (adaptive_multistart or catalecticant_guided_pruning):
                        arguments += (False,)
                    if not catalecticant_guided_pruning:
                        arguments += (False,)
                    arguments += (optimizer_gtol,)
                return executor.submit(_run_stability_case_worker, *arguments)

            submitted = {
                submit_case(case): (case, time.perf_counter())
                for case in pending_cases
            }
            for future in as_completed(submitted):
                case, started = submitted[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = _parallel_worker_failure_result(
                        case,
                        error,
                        time.perf_counter() - started,
                    )
                checkpoint(case, result)

    return [completed[case.case_id] for case in cases]


def _positive_worker_count(value: str) -> int:
    workers = int(value)
    if workers < 1:
        raise argparse.ArgumentTypeError("workers must be at least 1")
    return workers


def _positive_finite_float(value: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise argparse.ArgumentTypeError("value must be a positive finite float")
    return result


def _print_progress(
    completed: int,
    total: int,
    case: DoubleVandermondeBenchmarkCase,
    result: DoubleVandermondeBenchmarkResult,
) -> None:
    status = "success" if result.success else "failure"
    residual = (
        f"{result.moment_residual:.3e}"
        if result.moment_residual is not None
        else "n/a"
    )
    print(
        f"[{completed:>2}/{total}] {case.case_id}: {status}, "
        f"nnz={result.recovered_nnz}, residual={residual}, "
        f"runtime={result.runtime_seconds:.3f}s"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a held-out Double Vandermonde benchmark."
    )
    parser.add_argument(
        "--benchmark",
        choices=(
            "correctness",
            "stress",
            "stability",
            "high_degree",
            "scale",
            "scale-stress-v1",
            "structured_large_v1",
            "structured-extension-v1",
            "structured-extension-v1-pilot60",
            "general-extension-v1",
            "general-extension-v1-pilot40",
            "numerical-boundary-v1",
            "numerical-boundary-v1-pilot20",
            "general_waring_pilot_v1",
            "general_waring_large_v1",
            "general_waring_large_v1_pilot",
            "comparison",
            "ablation",
            "baseline_native_comparison",
        ),
        default="correctness",
    )
    parser.add_argument("--global-seed", type=int, default=None)
    parser.add_argument("--max-m", type=int, default=None)
    parser.add_argument("--max-n", type=int, default=None)
    parser.add_argument("--n-starts", type=int, default=8)
    parser.add_argument(
        "--retry-n-starts",
        type=_positive_worker_count,
        default=None,
        help=(
            "For supported staged benchmarks, rerun failed cases with this "
            "larger start budget."
        ),
    )
    parser.add_argument(
        "--catalecticant-guided-pruning",
        action="store_true",
        help="Skip only grids ruled out by an evaluable rank lower bound.",
    )
    parser.add_argument(
        "--adaptive-multistart",
        action="store_true",
        help=(
            "Use opt-in staged starts and stop only after a "
            "Catalecticant-certified fixed-grid result."
        ),
    )
    parser.add_argument(
        "--workers",
        type=_positive_worker_count,
        default=None,
        help=(
            "Number of case-level grouped-benchmark workers "
            "(default: 16 for scale-stress-v1, otherwise 1)."
        ),
    )
    parser.add_argument(
        "--case-timeout-seconds",
        type=_positive_finite_float,
        default=None,
        help=(
            "Maximum wall-clock seconds for one complete case."
            " Supported for scale-stress-v1, structured-extension-v1 variants, "
            "general-extension-v1 variants, and "
            "numerical-boundary-v1 variants."
        ),
    )
    parser.add_argument("--residual-tol", type=float, default=1e-8)
    parser.add_argument(
        "--optimizer-gtol",
        type=_positive_finite_float,
        default=None,
        help="SciPy nonlinear least-squares gtol (benchmark-specific default).",
    )
    case_selection = parser.add_mutually_exclusive_group()
    case_selection.add_argument(
        "--limit",
        type=_positive_worker_count,
        default=None,
        help="Run only the first N manifest cases (smoke/debug runs).",
    )
    case_selection.add_argument(
        "--case-id-file",
        type=Path,
        default=None,
        help=(
            "Run the listed case IDs in canonical manifest order "
            "(structured_large_v1, structured-extension-v1 variants, or "
            "general-extension-v1 variants, or scale-stress-v1 only)."
            " Numerical-boundary-v1 variants are also supported."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    is_stress = args.benchmark == "stress"
    is_stability = args.benchmark == "stability"
    is_high_degree = args.benchmark == "high_degree"
    is_scale = args.benchmark == "scale"
    is_scale_stress_v1 = args.benchmark == "scale-stress-v1"
    if args.workers is None:
        args.workers = 16 if is_scale_stress_v1 else 1
    is_structured_large_v1 = args.benchmark == "structured_large_v1"
    is_structured_extension_v1 = args.benchmark == "structured-extension-v1"
    is_structured_extension_v1_pilot = (
        args.benchmark == "structured-extension-v1-pilot60"
    )
    is_structured_extension_v1_variant = (
        is_structured_extension_v1 or is_structured_extension_v1_pilot
    )
    is_general_extension_v1_formal = args.benchmark == "general-extension-v1"
    is_general_extension_v1_pilot = (
        args.benchmark == "general-extension-v1-pilot40"
    )
    is_general_extension_v1_variant = (
        is_general_extension_v1_formal or is_general_extension_v1_pilot
    )
    is_numerical_boundary_v1_formal = (
        args.benchmark == "numerical-boundary-v1"
    )
    is_numerical_boundary_v1_pilot20 = (
        args.benchmark == "numerical-boundary-v1-pilot20"
    )
    is_numerical_boundary_v1 = (
        is_numerical_boundary_v1_formal or is_numerical_boundary_v1_pilot20
    )
    if args.optimizer_gtol is None:
        args.optimizer_gtol = (
            1e-12
            if (
                is_general_extension_v1_variant
                or is_numerical_boundary_v1
                or is_scale_stress_v1
            )
            else 1e-8
        )
    if (
        args.case_timeout_seconds is not None
        and not (
            is_structured_extension_v1
            or is_general_extension_v1_variant
            or is_numerical_boundary_v1
            or is_scale_stress_v1
        )
    ):
        raise ValueError(
            "--case-timeout-seconds is supported only with "
            "--benchmark scale-stress-v1, structured-extension-v1, a "
            "general-extension-v1 variant, or "
            "numerical-boundary-v1 variants."
        )
    is_general_waring_pilot = args.benchmark == "general_waring_pilot_v1"
    is_general_waring_large_full = args.benchmark == "general_waring_large_v1"
    is_general_waring_large_pilot = (
        args.benchmark == "general_waring_large_v1_pilot"
    )
    is_general_waring = (
        is_general_waring_pilot
        or is_general_waring_large_full
        or is_general_waring_large_pilot
    )
    is_comparison = args.benchmark == "comparison"
    is_ablation = args.benchmark == "ablation"
    is_baseline_native = args.benchmark == "baseline_native_comparison"
    is_grouped = (
        is_stability
        or is_high_degree
        or is_scale
        or is_structured_large_v1
        or is_structured_extension_v1_variant
        or is_general_waring
        or is_general_extension_v1_variant
        or is_numerical_boundary_v1
        or is_scale_stress_v1
    )
    if is_structured_extension_v1:
        if args.global_seed not in (None, 2050):
            raise ValueError(
                "structured-extension-v1 requires --global-seed 2050."
            )
        if args.n_starts != 8:
            raise ValueError(
                "structured-extension-v1 requires --n-starts 8."
            )
        if args.retry_n_starts not in (None, 16):
            raise ValueError(
                "structured-extension-v1 requires --retry-n-starts 16."
            )
        if args.residual_tol != 1e-8:
            raise ValueError(
                "structured-extension-v1 requires --residual-tol 1e-8."
            )
        if args.optimizer_gtol != 1e-8:
            raise ValueError(
                "structured-extension-v1 requires --optimizer-gtol 1e-8."
            )
        args.retry_n_starts = 16
        args.catalecticant_guided_pruning = True
        args.adaptive_multistart = True
    if is_scale_stress_v1:
        if args.global_seed not in (None, 2050):
            raise ValueError("scale-stress-v1 requires --global-seed 2050.")
        if args.max_m is not None or args.max_n is not None:
            raise ValueError(
                "scale-stress-v1 uses profile-specific candidate-grid/search "
                "metadata; "
                "do not pass --max-m or --max-n."
            )
        if args.n_starts != 8:
            raise ValueError("scale-stress-v1 requires --n-starts 8.")
        if args.retry_n_starts is not None:
            raise ValueError("scale-stress-v1 does not support staged retry.")
        if args.residual_tol != 1e-8:
            raise ValueError("scale-stress-v1 requires --residual-tol 1e-8.")
        if args.optimizer_gtol != 1e-12:
            raise ValueError("scale-stress-v1 requires --optimizer-gtol 1e-12.")
        if args.case_timeout_seconds not in (None, 600.0):
            raise ValueError(
                "scale-stress-v1 requires --case-timeout-seconds 600."
            )
        if args.limit is not None:
            raise ValueError(
                "scale-stress-v1 subset execution requires --case-id-file; "
                "--limit is not supported."
            )
        args.case_timeout_seconds = 600.0
        args.catalecticant_guided_pruning = True
        args.adaptive_multistart = True
    if is_general_extension_v1_variant:
        if args.global_seed not in (None, 2050):
            raise ValueError(
                f"{args.benchmark} requires --global-seed 2050."
            )
        if args.max_m is not None or args.max_n is not None:
            raise ValueError(
                f"{args.benchmark} uses profile-specific search "
                "bounds; do not pass --max-m or --max-n."
            )
        if args.n_starts != 8:
            raise ValueError(
                f"{args.benchmark} requires --n-starts 8."
            )
        if args.retry_n_starts not in (None, 16):
            raise ValueError(
                f"{args.benchmark} requires --retry-n-starts 16."
            )
        if args.residual_tol != 1e-8:
            raise ValueError(
                f"{args.benchmark} requires --residual-tol 1e-8."
            )
        if args.optimizer_gtol != 1e-12:
            raise ValueError(
                f"{args.benchmark} requires --optimizer-gtol 1e-12."
            )
        args.retry_n_starts = 16
        args.catalecticant_guided_pruning = True
        args.adaptive_multistart = True
    if is_numerical_boundary_v1:
        if args.global_seed not in (None, 2050):
            raise ValueError(
                f"{args.benchmark} requires --global-seed 2050."
            )
        if args.max_m is not None or args.max_n is not None:
            raise ValueError(
                f"{args.benchmark} uses profile-specific search "
                "bounds; do not pass --max-m or --max-n."
            )
        if args.n_starts != 8:
            raise ValueError(
                f"{args.benchmark} requires --n-starts 8."
            )
        if args.retry_n_starts not in (None, 16):
            raise ValueError(
                f"{args.benchmark} requires --retry-n-starts 16."
            )
        if args.residual_tol != 1e-8:
            raise ValueError(
                f"{args.benchmark} requires --residual-tol 1e-8."
            )
        if args.optimizer_gtol != 1e-12:
            raise ValueError(
                f"{args.benchmark} requires --optimizer-gtol 1e-12."
            )
        args.retry_n_starts = 16
        args.catalecticant_guided_pruning = True
        args.adaptive_multistart = True
        if (
            is_numerical_boundary_v1_formal
            and args.case_timeout_seconds is None
        ):
            args.case_timeout_seconds = 3600.0
    if args.retry_n_starts is not None:
        if not (
            is_general_waring
            or is_structured_extension_v1
            or is_general_extension_v1_variant
            or is_numerical_boundary_v1
        ):
            raise ValueError(
                "--retry-n-starts is supported only with structured-extension-v1, "
                "general_waring_pilot_v1, general_waring_large_v1, or "
                "general_waring_large_v1_pilot, or "
                "general-extension-v1 variants, or "
                "numerical-boundary-v1 variants."
            )
        if args.retry_n_starts <= args.n_starts:
            raise ValueError("--retry-n-starts must be greater than --n-starts.")
    supports_case_id_file = (
        is_structured_large_v1
        or is_structured_extension_v1_variant
        or is_general_extension_v1_variant
        or is_numerical_boundary_v1
        or is_scale_stress_v1
    )
    if args.case_id_file is not None and not supports_case_id_file:
        raise ValueError(
            "--case-id-file is supported only with --benchmark "
            "structured_large_v1, structured-extension-v1, or "
            "structured-extension-v1-pilot60, or "
            "general-extension-v1 variants, or "
            "numerical-boundary-v1 variants, or scale-stress-v1."
        )
    if args.adaptive_multistart and (
        is_comparison or is_ablation or is_baseline_native
    ):
        raise ValueError(
            "--adaptive-multistart is currently supported by correctness, "
            "stress, stability, high_degree, scale, and "
            "structured_large_v1 and general-Waring benchmarks only."
        )
    if args.catalecticant_guided_pruning and (
        is_comparison or is_ablation or is_baseline_native
    ):
        raise ValueError(
            "--catalecticant-guided-pruning is currently supported by "
            "correctness, stress, stability, high_degree, scale, and "
            "structured_large_v1 and general-Waring benchmarks only."
        )
    if args.optimizer_gtol != 1e-8 and (
        is_comparison or is_ablation or is_baseline_native
    ):
        raise ValueError(
            "--optimizer-gtol is currently supported by correctness, stress, "
            "stability, high_degree, scale, structured_large_v1, and "
            "general-Waring benchmarks only."
        )
    default_seed = {
        "correctness": 2027,
        "stress": 2028,
        "stability": 2030,
        "high_degree": 2031,
        "scale": 2032,
        "scale-stress-v1": 2050,
        "structured_large_v1": 2040,
        "structured-extension-v1": 2050,
        "structured-extension-v1-pilot60": 2050,
        "general-extension-v1": 2050,
        "general-extension-v1-pilot40": 2050,
        "numerical-boundary-v1": 2050,
        "numerical-boundary-v1-pilot20": 2050,
        "general_waring_pilot_v1": 2060,
        "general_waring_large_v1": 2050,
        "general_waring_large_v1_pilot": 2050,
        "comparison": 2033,
        "ablation": 2033,
        "baseline_native_comparison": 2026,
    }
    global_seed = (
        args.global_seed
        if args.global_seed is not None
        else default_seed[args.benchmark]
    )
    default_grid_bound = (
        12
        if is_scale_stress_v1
        else 6
        if is_structured_extension_v1_variant
        else 5
        if (
            is_scale
            or is_structured_large_v1
            or is_general_extension_v1_variant
            or is_numerical_boundary_v1
        )
        else (4 if is_stress or is_general_waring else 3)
    )
    max_m = args.max_m if args.max_m is not None else default_grid_bound
    max_n = args.max_n if args.max_n is not None else default_grid_bound
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (
            Path(f"results/double_vandermonde_baseline_native_seed{global_seed}")
            if is_baseline_native
            else (
                Path(
                    "results/"
                    f"double_vandermonde_{args.benchmark}_seed{global_seed}"
                )
                if is_grouped or is_comparison or is_ablation
                else Path(f"results/double_vandermonde_{args.benchmark}")
            )
        )
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Double Vandermonde held-out {args.benchmark} benchmark")
    if is_baseline_native:
        generator = generate_baseline_native_comparison_cases
    elif is_comparison or is_ablation:
        generator = generate_double_vandermonde_comparison_cases
    elif is_stress:
        generator = generate_double_vandermonde_stress_cases
    elif is_scale:
        generator = generate_double_vandermonde_scale_cases
    elif is_scale_stress_v1:
        generator = generate_double_vandermonde_scale_stress_v1_cases
    elif is_structured_large_v1:
        generator = generate_double_vandermonde_structured_large_v1_cases
    elif is_structured_extension_v1:
        generator = generate_double_vandermonde_structured_extension_v1_cases
    elif is_structured_extension_v1_pilot:
        generator = (
            generate_double_vandermonde_structured_extension_v1_pilot_cases
        )
    elif is_general_extension_v1_formal:
        generator = generate_double_vandermonde_general_extension_v1_cases
    elif is_general_extension_v1_pilot:
        generator = generate_double_vandermonde_general_extension_v1_pilot_cases
    elif is_numerical_boundary_v1_formal:
        generator = generate_double_vandermonde_numerical_boundary_v1_cases
    elif is_numerical_boundary_v1_pilot20:
        generator = (
            generate_double_vandermonde_numerical_boundary_v1_pilot_cases
        )
    elif is_general_waring_pilot:
        generator = generate_general_waring_pilot_benchmark_cases
    elif is_general_waring_large_full:
        generator = generate_general_waring_large_v1_benchmark_cases
    elif is_general_waring_large_pilot:
        generator = generate_general_waring_large_v1_pilot_benchmark_cases
    elif is_high_degree:
        generator = generate_double_vandermonde_high_degree_cases
    elif is_stability:
        generator = generate_double_vandermonde_stability_cases
    else:
        generator = generate_double_vandermonde_correctness_cases
    generated_manifest = generator(global_seed=global_seed)
    full_manifest = (
        _adapt_numerical_boundary_v1_pilot_cases(generated_manifest)
        if is_numerical_boundary_v1
        else (
            _adapt_general_extension_v1_pilot_cases(generated_manifest)
            if is_general_extension_v1_variant
            else generated_manifest
        )
    )
    if is_structured_large_v1:
        validate_double_vandermonde_structured_large_v1_manifest(full_manifest)
    if args.case_id_file is not None:
        requested_case_ids = _read_case_ids(args.case_id_file)
        cases = _select_cases_by_id(
            full_manifest,
            requested_case_ids,
            benchmark_name=args.benchmark,
        )
    else:
        cases = (
            full_manifest[:args.limit]
            if args.limit is not None
            else full_manifest
        )
    search_description = (
        f"case-specific bounds capped by {max_m} x {max_n}"
        if (
            is_structured_large_v1
            or is_structured_extension_v1_variant
            or is_general_waring
            or is_general_extension_v1_variant
            or is_numerical_boundary_v1
            or is_scale_stress_v1
        )
        else f"1..{max_m} x 1..{max_n}"
    )
    print(
        f"Generated {len(cases)} cases; search grid {search_description}, "
        f"starts={args.n_starts}."
    )

    config = {
        "benchmark": args.benchmark,
        "case_count": len(cases),
        "global_seed": global_seed,
        "max_m": max_m,
        "max_n": max_n,
        "n_starts": args.n_starts,
        "initial_n_starts": args.n_starts,
        "retry_n_starts": args.retry_n_starts,
        "optimizer_gtol": args.optimizer_gtol,
        "catalecticant_guided_pruning": (
            args.catalecticant_guided_pruning
        ),
        "adaptive_multistart": args.adaptive_multistart,
        "limit": args.limit,
        "case_filter_type": (
            "case_id_file"
            if args.case_id_file is not None
            else (
                "full_manifest"
                if is_general_waring_large_full or is_scale_stress_v1
                else None
            )
        ),
        "case_id_hash": (
            _case_id_hash(cases)
            if (
                args.case_id_file is not None
                or is_general_waring_large_full
                or is_scale_stress_v1
            )
            else None
        ),
        "output_dir": str(output_dir),
        "residual_tol": args.residual_tol,
        "solver_seed_policy": "case_seed",
        "search_bound_policy": (
            (
                "profile_fixed_candidate_grid_BCD_auto_grid_AE"
                if is_scale_stress_v1
                else "case_metadata"
            )
            if (
                is_structured_large_v1
                or is_structured_extension_v1_variant
                or is_general_waring
                or is_general_extension_v1_variant
                or is_numerical_boundary_v1
                or is_scale_stress_v1
            )
            else "global"
        ),
        "workers": args.workers,
    }
    if is_scale_stress_v1:
        config["execution_scope"] = (
            "subset" if args.case_id_file is not None else "full"
        )
        config["planned_total"] = len(full_manifest)
        config["profile_execution_modes"] = dict(
            _SCALE_STRESS_V1_PROFILE_EXECUTION_MODES
        )
    if args.case_timeout_seconds is not None:
        config["case_timeout_seconds"] = args.case_timeout_seconds
    if is_baseline_native:
        config["solver_seed_policy"] = "global_seed_plus_source_index"
        config["degrees"] = [3, 4, 5]
        config["ranks"] = [1, 2, 3]
        config["samples_per_setting"] = 3
        config["chart_priority"] = ["x", "y", "z"]
        config["paired_out_of_model_policy"] = "exclude_from_paired_denominator"
    if is_ablation:
        config["variants"] = list(ABLATION_VARIANTS)
        config["full_n_starts"] = args.n_starts
        config["single_start_n_starts"] = 1
        config["fixed_m"] = 3
        config["fixed_n"] = 3
        config["no_pruning_available"] = False
    results_path = output_dir / "results.csv"
    summary_path = output_dir / "summary.json"
    config_path = output_dir / "config.json"

    if is_baseline_native:
        if args.workers != 1:
            raise ValueError(
                "Baseline-native comparison is intentionally serial; "
                "use --workers 1."
            )
        results = run_baseline_native_comparison_benchmark(
            cases,
            max_m=max_m,
            max_n=max_n,
            n_starts=args.n_starts,
            residual_tol=args.residual_tol,
            progress_callback=_print_baseline_native_progress,
        )
    elif is_ablation:
        if args.workers != 1:
            raise ValueError(
                "Ablation benchmark is intentionally serial; use --workers 1."
            )
        if results_path.exists() and not config_path.exists():
            raise ValueError(
                "Cannot resume ablation benchmark: results.csv exists "
                "without config.json."
            )
        _validate_ablation_resume_config(config, config_path)
        _atomic_write_json(config, config_path)
        ablation_records = _run_resumable_ablation_benchmark(
            cases,
            results_path=results_path,
            max_m=max_m,
            max_n=max_n,
            full_n_starts=args.n_starts,
            fixed_m=3,
            fixed_n=3,
            residual_tol=args.residual_tol,
        )
        results = _ablation_records_for_summary(cases, ablation_records)
    elif is_comparison:
        if args.workers != 1:
            raise ValueError(
                "Comparison benchmark is intentionally serial; use --workers 1."
            )
        if results_path.exists() and not config_path.exists():
            raise ValueError(
                "Cannot resume comparison benchmark: results.csv exists "
                "without config.json."
            )
        _validate_resume_config(config, config_path)
        _atomic_write_json(config, config_path)
        results = _run_resumable_comparison_benchmark(
            cases,
            results_path=results_path,
            max_m=max_m,
            max_n=max_n,
            n_starts=args.n_starts,
            residual_tol=args.residual_tol,
        )
    elif is_scale_stress_v1:
        if results_path.exists() and not config_path.exists():
            raise ValueError(
                "Cannot resume scale-stress-v1: results.csv exists without "
                "config.json."
            )
        _validate_resume_config(config, config_path)
        _atomic_write_json(config, config_path)
        results, scale_stress_summary = _run_scale_stress_v1_benchmark(
            cases,
            full_manifest=full_manifest,
            results_path=results_path,
            summary_path=summary_path,
            execution_scope=str(config["execution_scope"]),
            workers=args.workers,
            n_starts=args.n_starts,
            residual_tol=args.residual_tol,
            optimizer_gtol=args.optimizer_gtol,
            adaptive_multistart=args.adaptive_multistart,
            catalecticant_guided_pruning=args.catalecticant_guided_pruning,
            case_timeout_seconds=args.case_timeout_seconds,
        )
    elif is_grouped:
        if results_path.exists() and not config_path.exists():
            raise ValueError(
                "Cannot resume grouped benchmark: results.csv exists "
                "without config.json."
            )
        _validate_resume_config(config, config_path)
        _atomic_write_json(config, config_path)
        results = _run_resumable_stability_benchmark(
            cases,
            results_path=results_path,
            max_m=max_m,
            max_n=max_n,
            n_starts=args.n_starts,
            retry_n_starts=args.retry_n_starts,
            residual_tol=args.residual_tol,
            optimizer_gtol=args.optimizer_gtol,
            adaptive_multistart=args.adaptive_multistart,
            catalecticant_guided_pruning=(
                args.catalecticant_guided_pruning
            ),
            use_case_search_bounds=(
                is_structured_large_v1
                or is_structured_extension_v1_variant
                or is_general_waring
                or is_general_extension_v1_variant
                or is_numerical_boundary_v1
            ),
            workers=args.workers,
            case_timeout_seconds=args.case_timeout_seconds,
            batch_runner=(
                run_general_waring_pilot_benchmark
                if (
                    is_general_waring
                    or is_structured_extension_v1
                    or is_general_extension_v1_variant
                    or is_numerical_boundary_v1
                ) and args.retry_n_starts is not None
                else (
                    run_double_vandermonde_scale_benchmark
                    if is_scale
                    else (
                        run_double_vandermonde_high_degree_benchmark
                        if is_high_degree
                        else run_double_vandermonde_stability_benchmark
                    )
                )
            ),
            record_only_result_factory=(
                _general_extension_v1_record_only_result
                if is_general_extension_v1_variant
                else None
            ),
            result_transform=(
                _attach_numerical_boundary_v1_result_metadata
                if is_numerical_boundary_v1
                else (
                    _attach_general_extension_v1_result_metadata
                    if is_general_extension_v1_variant
                    else None
                )
            ),
        )
    else:
        benchmark_kwargs = {}
        if args.catalecticant_guided_pruning:
            benchmark_kwargs["catalecticant_guided_pruning"] = True
        if args.adaptive_multistart:
            benchmark_kwargs["adaptive_multistart"] = True
        if args.optimizer_gtol != 1e-8:
            benchmark_kwargs["optimizer_gtol"] = args.optimizer_gtol
        results = run_double_vandermonde_correctness_benchmark(
            cases,
            max_m=max_m,
            max_n=max_n,
            n_starts=args.n_starts,
            residual_tol=args.residual_tol,
            progress_callback=_print_progress,
            **benchmark_kwargs,
        )
    if is_scale_stress_v1:
        summary = scale_stress_summary
    elif is_baseline_native:
        summary = summarize_baseline_native_comparison_benchmark(results)
    elif is_ablation:
        summary = summarize_double_vandermonde_ablation_benchmark(results)
    elif is_comparison:
        summary = summarize_double_vandermonde_baseline_comparison(results)
    elif is_stress:
        summary = summarize_double_vandermonde_stress_benchmark(results)
    elif is_scale:
        summary = summarize_double_vandermonde_scale_benchmark(results)
    elif is_high_degree:
        summary = summarize_double_vandermonde_high_degree_benchmark(results)
    elif is_stability:
        summary = summarize_double_vandermonde_stability_benchmark(results)
    elif is_numerical_boundary_v1:
        summary = _summarize_numerical_boundary_v1_pilot(results)
    elif is_general_extension_v1_variant:
        summary = _summarize_general_extension_v1_pilot(results)
    elif is_structured_large_v1 or is_structured_extension_v1_variant:
        summary = summarize_double_vandermonde_stability_benchmark(results)
    elif is_general_waring:
        summary = summarize_general_waring_pilot_benchmark(results)
    else:
        summary = summarize_double_vandermonde_correctness_benchmark(results)
    summary["optimizer_gtol"] = args.optimizer_gtol
    if (
        is_general_waring
        or is_structured_extension_v1
        or is_general_extension_v1_variant
        or is_numerical_boundary_v1
        or is_scale_stress_v1
    ):
        summary["initial_n_starts"] = args.n_starts
        summary["retry_n_starts"] = args.retry_n_starts
    if is_baseline_native:
        _write_baseline_native_results_csv(results, results_path)
    elif not is_grouped and not is_comparison and not is_ablation:
        _write_results_csv(results, results_path)
    _atomic_write_json(summary, summary_path)
    _atomic_write_json(config, config_path)

    if is_baseline_native:
        print(
            f"Completed baseline-native comparison: paired="
            f"{summary['paired_evaluable_count']}/{summary['total_cases']}, "
            f"out_of_model={summary['out_of_model_count']}."
        )
        print(f"Results written to {output_dir}")
        return 0

    if is_ablation:
        full_summary = summary["variants"][FULL]
        print(
            f"Completed ablation: full {full_summary['success_count']}/"
            f"{full_summary['available_count']} successful; "
            f"{NO_PRUNING}=unavailable."
        )
        print(f"Results written to {output_dir}")
        return 0

    if is_comparison:
        overall = summary["overall"]
        double_summary = overall["double_vandermonde"]
        baseline_summary = overall["baseline"]
        print(
            "Completed: Double Vandermonde "
            f"{double_summary['success_count']}/{double_summary['total']} "
            f"successful ({float(double_summary['success_rate']):.1%}); "
            "baseline "
            f"{baseline_summary['success_count']}/{baseline_summary['total']} "
            f"successful ({float(baseline_summary['success_rate']):.1%})."
        )
        print(f"Results written to {output_dir}")
        return 0

    if is_general_extension_v1_variant:
        print(
            f"Completed G2 {args.benchmark}: solver "
            f"{summary['solver_success_count']}/"
            f"{summary['solver_evaluable_count']} successful; "
            f"solver failures={summary['solver_failure_count']}; "
            f"record-only={summary['record_only_count']}."
        )
        print(f"Results written to {output_dir}")
        return 0

    if is_numerical_boundary_v1:
        print(
            f"Completed G3 {args.benchmark}: exact in-model "
            f"{summary['in_model_success_count']}/"
            f"{summary['in_model_count']} successful; "
            "noisy/non-exact "
            f"{summary['noisy_non_exact_boundary_success_count']}/"
            f"{summary['noisy_non_exact_boundary_count']} successful."
        )
        print(f"Results written to {output_dir}")
        return 0

    if is_scale_stress_v1:
        print(
            "Completed scale-stress-v1: "
            f"attempted={summary['attempted_total']}, "
            f"skipped={summary['skipped_total']}, "
            f"success={summary['success_count']}."
        )
        print(f"Results written to {output_dir}")
        return 0

    display_summary = (
        summary
        if is_general_waring
        else (summary["overall"] if is_grouped else summary)
    )
    success_rate = display_summary["success_rate"]
    success_rate_text = (
        f"{float(success_rate):.1%}" if success_rate is not None else "n/a"
    )
    print(
        f"Completed: {display_summary['success_count']}/"
        f"{display_summary['total']} successful "
        f"({success_rate_text}); total runtime "
        f"{float(display_summary['total_runtime_seconds']):.3f}s."
    )
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
