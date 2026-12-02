"""Diagnose the six failed general-Waring pilot cases without changing solvers.

Tests A/B use the existing auto-grid API.  Tests C/D use the existing
fixed-grid polynomial solver with, respectively, exact planted affine nodes
and one deterministic 1e-2 perturbation of those nodes.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from _double_vandermonde_case_parallel import (  # noqa: E402
    positive_worker_count,
    run_case_tasks_in_order,
)

from ternary_waring.double_vandermonde_sparse.benchmark import (  # noqa: E402
    _optimal_node_permutation,
)
from ternary_waring.double_vandermonde_sparse.general_waring_cases import (  # noqa: E402
    GeneralWaringCase,
    generate_general_waring_pilot_cases,
)
from ternary_waring.double_vandermonde_sparse.initialization import (  # noqa: E402
    generate_initial_bc,
)
from ternary_waring.double_vandermonde_sparse.mn_search import (  # noqa: E402
    solve_double_vandermonde_auto_mn,
)
from ternary_waring.double_vandermonde_sparse.solver import (  # noqa: E402
    solve_double_vandermonde_polynomial,
)
from ternary_waring.rank_diagnostics import (  # noqa: E402
    catalecticant_rank_lower_bound,
)


GLOBAL_SEED = 2060
DIAGNOSTIC_SEED = 2061
RESIDUAL_TOL = 1e-8
INIT_SCALE = 1.0
PERTURBATION_SCALE = 1e-2
FAILURE_CASE_IDS = (
    "general_waring_v1_d08_r03_closer_linear_forms_i0000",
    "general_waring_v1_d12_r01_normal_i0000",
    "general_waring_v1_d12_r03_closer_linear_forms_i0000",
    "general_waring_v1_d12_r04_closer_linear_forms_i0000",
    "general_waring_v1_d15_r03_normal_i0000",
    "general_waring_v1_d15_r03_closer_linear_forms_i0000",
)
D12_R1_CASE_ID = "general_waring_v1_d12_r01_normal_i0000"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_pilot_failure_diagnostic"
)


@dataclass(frozen=True)
class DiagnosticTestSpec:
    """One fixed diagnostic configuration."""

    test_name: str
    solver_mode: str
    n_starts: int
    initialization_type: str
    perturbation_scale: float | None = None


@dataclass
class DiagnosticResult:
    """One case/test outcome with initialization and recovery diagnostics."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty_class: str
    test_name: str
    success: bool
    selected_m: int | None
    selected_n: int | None
    recovered_nnz: int | None
    rank_lower_bound: int
    moment_residual: float | None
    polynomial_residual: float | None
    runtime_seconds: float
    initialization_type: str
    n_starts: int
    initial_b_error_to_planted: float | None
    initial_c_error_to_planted: float | None
    recovered_node_error: float | None
    recovered_weight_error: float | None
    requested_n_starts: int | None
    executed_n_starts: int | None
    early_stopped: bool | None
    early_stop_stage: int | None
    early_stop_reason: str | None
    failure_reason: str | None = None


RESULT_FIELDS = tuple(DiagnosticResult.__dataclass_fields__)


def select_failure_cases() -> list[GeneralWaringCase]:
    """Return the six reported failures in a stable diagnostic order."""
    manifest = generate_general_waring_pilot_cases(global_seed=GLOBAL_SEED)
    by_id = {case.case_id: case for case in manifest}
    missing = [case_id for case_id in FAILURE_CASE_IDS if case_id not in by_id]
    if missing:
        raise ValueError(f"General-Waring manifest is missing case IDs: {missing}")
    return [by_id[case_id] for case_id in FAILURE_CASE_IDS]


def required_test_specs() -> tuple[DiagnosticTestSpec, ...]:
    """Return the mandatory A/B/C configurations."""
    return (
        DiagnosticTestSpec("A_control_auto_8", "auto_mn", 8, "auto_init"),
        DiagnosticTestSpec("B_more_starts_auto_32", "auto_mn", 32, "auto_init"),
        DiagnosticTestSpec(
            "C_planted_fixed_grid",
            "fixed_grid",
            1,
            "planted_exact",
        ),
    )


def perturbed_test_spec() -> DiagnosticTestSpec:
    """Return Test D, which is permitted only after planted-init success."""
    return DiagnosticTestSpec(
        "D_perturbed_planted_1e-2",
        "fixed_grid",
        1,
        "planted_perturbed",
        PERTURBATION_SCALE,
    )


def assert_initialization_prefix_consistency(case: GeneralWaringCase) -> None:
    """Verify that the 32-start list begins with the formal 8-start list."""
    count = case.planted_term_count
    starts_8 = generate_initial_bc(
        count, count, n_starts=8, seed=case.case_seed, scale=INIT_SCALE
    )
    starts_32 = generate_initial_bc(
        count, count, n_starts=32, seed=case.case_seed, scale=INIT_SCALE
    )
    for index, (expected_b, expected_c) in enumerate(starts_8):
        actual_b, actual_c = starts_32[index]
        np.testing.assert_array_equal(actual_b, expected_b)
        np.testing.assert_array_equal(actual_c, expected_c)


def _perturbation_rng(case: GeneralWaringCase) -> np.random.Generator:
    """Create a stable case-specific stream without Python's hash()."""
    sequence = np.random.SeedSequence(
        (DIAGNOSTIC_SEED, case.case_seed, case.degree, case.planted_term_count)
    )
    return np.random.default_rng(sequence)


def perturbed_planted_nodes(
    case: GeneralWaringCase,
    scale: float = PERTURBATION_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply deterministic relative plus additive noise to planted nodes."""
    rng = _perturbation_rng(case)

    def perturb(values: np.ndarray) -> np.ndarray:
        relative = rng.normal(0.0, scale, size=len(values))
        additive = rng.normal(0.0, scale, size=len(values))
        return values * (1.0 + relative) + additive

    return perturb(case.beta_values), perturb(case.gamma_values)


def _initial_node_errors(
    case: GeneralWaringCase,
    initial_b: np.ndarray | None,
    initial_c: np.ndarray | None,
) -> tuple[float | None, float | None]:
    if initial_b is None or initial_c is None:
        return None, None
    return (
        float(np.max(np.abs(initial_b - case.beta_values))),
        float(np.max(np.abs(initial_c - case.gamma_values))),
    )


def _recovery_errors(
    case: GeneralWaringCase,
    result: object,
    selected_m: int | None,
    selected_n: int | None,
) -> tuple[float | None, float | None]:
    """Compare nodes and diagonal matching weights when dimensions permit."""
    count = case.planted_term_count
    if (selected_m, selected_n) != (count, count):
        return None, None
    b_permutation, b_error, _ = _optimal_node_permutation(
        case.beta_values, np.asarray(result.b)
    )
    c_permutation, c_error, _ = _optimal_node_permutation(
        case.gamma_values, np.asarray(result.c)
    )
    if b_error is None or c_error is None:
        return None, None
    node_error = max(b_error, c_error)
    gamma = np.asarray(result.Gamma)
    if (
        b_permutation is None
        or c_permutation is None
        or gamma.shape != (count, count)
        or not np.all(np.isfinite(gamma))
    ):
        return node_error, None
    aligned = gamma[np.ix_(b_permutation, c_permutation)]
    expected = np.diag(case.affine_weight_values)
    return node_error, float(np.max(np.abs(aligned - expected)))


def _failure_result(
    case: GeneralWaringCase,
    spec: DiagnosticTestSpec,
    rank_lower_bound: int,
    started: float,
    error: Exception,
    initial_b: np.ndarray | None,
    initial_c: np.ndarray | None,
) -> DiagnosticResult:
    initial_b_error, initial_c_error = _initial_node_errors(
        case, initial_b, initial_c
    )
    fixed = spec.solver_mode == "fixed_grid"
    return DiagnosticResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        test_name=spec.test_name,
        success=False,
        selected_m=case.planted_term_count if fixed else None,
        selected_n=case.planted_term_count if fixed else None,
        recovered_nnz=None,
        rank_lower_bound=rank_lower_bound,
        moment_residual=None,
        polynomial_residual=None,
        runtime_seconds=time.perf_counter() - started,
        initialization_type=spec.initialization_type,
        n_starts=spec.n_starts,
        initial_b_error_to_planted=initial_b_error,
        initial_c_error_to_planted=initial_c_error,
        recovered_node_error=None,
        recovered_weight_error=None,
        requested_n_starts=None,
        executed_n_starts=None,
        early_stopped=None,
        early_stop_stage=None,
        early_stop_reason=None,
        failure_reason=f"{type(error).__name__}: {error}",
    )


def run_diagnostic_test(
    case: GeneralWaringCase,
    spec: DiagnosticTestSpec,
    rank_lower_bound: int,
) -> DiagnosticResult:
    """Run one existing solver path without altering the planted case."""
    initial_b: np.ndarray | None = None
    initial_c: np.ndarray | None = None
    if spec.initialization_type == "planted_exact":
        initial_b = case.beta_values.copy()
        initial_c = case.gamma_values.copy()
    elif spec.initialization_type == "planted_perturbed":
        initial_b, initial_c = perturbed_planted_nodes(
            case, float(spec.perturbation_scale)
        )

    started = time.perf_counter()
    try:
        if spec.solver_mode == "auto_mn":
            result = solve_double_vandermonde_auto_mn(
                case.polynomial,
                max_m=case.search_max_m,
                max_n=case.search_max_n,
                n_starts=spec.n_starts,
                seed=case.case_seed,
                init_scale=INIT_SCALE,
                residual_tol=RESIDUAL_TOL,
                rank_lower_bound=rank_lower_bound,
                catalecticant_guided_pruning=True,
                adaptive_multistart=True,
            )
            selected_m = result.selected_m
            selected_n = result.selected_n
        elif spec.solver_mode == "fixed_grid":
            if initial_b is None or initial_c is None:
                raise ValueError("fixed-grid diagnostic requires explicit nodes")
            result = solve_double_vandermonde_polynomial(
                case.polynomial,
                initial_b,
                initial_c,
                residual_tol=RESIDUAL_TOL,
                n_starts=spec.n_starts,
                seed=case.case_seed,
            )
            selected_m = case.planted_term_count
            selected_n = case.planted_term_count
        else:
            raise ValueError(f"unknown solver_mode: {spec.solver_mode!r}")
    except Exception as error:
        return _failure_result(
            case,
            spec,
            rank_lower_bound,
            started,
            error,
            initial_b,
            initial_c,
        )

    initial_b_error, initial_c_error = _initial_node_errors(
        case, initial_b, initial_c
    )
    recovered_node_error, recovered_weight_error = _recovery_errors(
        case, result, selected_m, selected_n
    )
    return DiagnosticResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        test_name=spec.test_name,
        success=bool(result.success),
        selected_m=selected_m,
        selected_n=selected_n,
        recovered_nnz=result.nnz,
        rank_lower_bound=rank_lower_bound,
        moment_residual=result.residual_norm,
        polynomial_residual=result.polynomial_residual,
        runtime_seconds=time.perf_counter() - started,
        initialization_type=spec.initialization_type,
        n_starts=spec.n_starts,
        initial_b_error_to_planted=initial_b_error,
        initial_c_error_to_planted=initial_c_error,
        recovered_node_error=recovered_node_error,
        recovered_weight_error=recovered_weight_error,
        requested_n_starts=getattr(result, "requested_n_starts", spec.n_starts),
        executed_n_starts=getattr(result, "executed_n_starts", spec.n_starts),
        early_stopped=getattr(result, "early_stopped", False),
        early_stop_stage=getattr(result, "early_stop_stage", None),
        early_stop_reason=getattr(result, "early_stop_reason", None),
        failure_reason=None if result.success else result.message,
    )


def run_case_diagnostic(case: GeneralWaringCase) -> list[DiagnosticResult]:
    """Run A/B/C and run D only when C establishes local recoverability."""
    assert_initialization_prefix_consistency(case)
    rank_lower_bound, _ = catalecticant_rank_lower_bound(case.polynomial)
    results = [
        run_diagnostic_test(case, spec, int(rank_lower_bound))
        for spec in required_test_specs()
    ]
    planted_result = next(
        result for result in results if result.test_name == "C_planted_fixed_grid"
    )
    if planted_result.success:
        results.append(
            run_diagnostic_test(case, perturbed_test_spec(), int(rank_lower_bound))
        )
    return results


def classify_case_results(
    results: Sequence[DiagnosticResult],
) -> dict[str, bool]:
    """Return independent rescue labels for one failed formal case."""
    by_name = {result.test_name: result for result in results}
    more_starts = bool(by_name["B_more_starts_auto_32"].success)
    planted = bool(by_name["C_planted_fixed_grid"].success)
    perturbed = bool(
        by_name.get("D_perturbed_planted_1e-2")
        and by_name["D_perturbed_planted_1e-2"].success
    )
    return {
        "more_starts_rescued": more_starts,
        "planted_init_rescued": planted,
        "perturbed_planted_rescued": perturbed,
        "local_solver_still_failed": not (more_starts or planted or perturbed),
    }


def summarize_results(
    cases: Sequence[GeneralWaringCase],
    results: Sequence[DiagnosticResult],
) -> dict[str, object]:
    """Summarize independent rescue labels and diagnostic runtimes."""
    classifications = {
        case.case_id: classify_case_results(
            [result for result in results if result.case_id == case.case_id]
        )
        for case in cases
    }
    runtimes = [result.runtime_seconds for result in results]
    labels = (
        "more_starts_rescued",
        "planted_init_rescued",
        "perturbed_planted_rescued",
        "local_solver_still_failed",
    )
    d12_r1_results = {
        result.test_name: result
        for result in results
        if result.case_id == D12_R1_CASE_ID
    }
    control = d12_r1_results.get("A_control_auto_8")
    planted = d12_r1_results.get("C_planted_fixed_grid")
    machine_precision_threshold = 1e-12
    planted_machine_precision = bool(
        planted is not None
        and planted.moment_residual is not None
        and planted.polynomial_residual is not None
        and planted.moment_residual <= machine_precision_threshold
        and planted.polynomial_residual <= machine_precision_threshold
    )
    return {
        "global_seed": GLOBAL_SEED,
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "case_count": len(cases),
        "test_result_count": len(results),
        "residual_tol": RESIDUAL_TOL,
        "init_scale": INIT_SCALE,
        "perturbation_scale": PERTURBATION_SCALE,
        "classifications": classifications,
        "classification_counts": {
            label: sum(flags[label] for flags in classifications.values())
            for label in labels
        },
        "d12_r1_tolerance_amplification_check": {
            "case_id": D12_R1_CASE_ID,
            "control_success": control.success if control is not None else None,
            "control_moment_residual": (
                control.moment_residual if control is not None else None
            ),
            "control_polynomial_residual": (
                control.polynomial_residual if control is not None else None
            ),
            "planted_init_success": (
                planted.success if planted is not None else None
            ),
            "planted_init_moment_residual": (
                planted.moment_residual if planted is not None else None
            ),
            "planted_init_polynomial_residual": (
                planted.polynomial_residual if planted is not None else None
            ),
            "planted_init_machine_precision": planted_machine_precision,
            "consistent_with_tolerance_amplification": bool(
                control is not None
                and not control.success
                and planted is not None
                and planted.success
                and planted_machine_precision
            ),
        },
        "total_runtime_seconds": float(sum(runtimes)),
        "median_runtime_seconds": (
            float(statistics.median(runtimes)) if runtimes else None
        ),
    }


def _write_results_csv(results: Sequence[DiagnosticResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def _write_summary(summary: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose the six failed general-Waring pilot cases."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=positive_worker_count, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = select_failure_cases()
    def report(completed, total, case, case_results):
        print(f"[{completed}/{total}] {case.case_id}")
        print(f"  classification: {classify_case_results(case_results)}")

    grouped_results = run_case_tasks_in_order(
        cases, run_case_diagnostic, workers=args.workers, progress=report
    )
    all_results = [result for case_results in grouped_results for result in case_results]

    output_dir = args.output_dir.resolve()
    _write_results_csv(all_results, output_dir / "results.csv")
    summary = summarize_results(cases, all_results)
    summary["workers"] = args.workers
    _write_summary(summary, output_dir / "summary.json")
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
