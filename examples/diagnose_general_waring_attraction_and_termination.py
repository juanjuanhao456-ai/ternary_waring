"""Diagnose attraction basins and optimizer termination for pilot failures.

This external diagnostic keeps the six planted polynomials and the fixed
diagonal matching support unchanged.  It runs one Variable Projection update
from exact and deterministically perturbed planted nodes while temporarily
observing SciPy's unmodified ``OptimizeResult``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from _double_vandermonde_case_parallel import (  # noqa: E402
    positive_worker_count,
    run_case_tasks_in_order,
)

from diagnose_general_waring_pilot_failures import (  # noqa: E402
    FAILURE_CASE_IDS,
    perturbed_planted_nodes,
)
from ternary_waring.double_vandermonde_sparse import (  # noqa: E402
    variable_projection as variable_projection_module,
)
from ternary_waring.double_vandermonde_sparse.general_waring_cases import (  # noqa: E402
    GeneralWaringCase,
    generate_general_waring_pilot_cases,
)
from ternary_waring.double_vandermonde_sparse.moments import (  # noqa: E402
    polynomial_to_moment_vector,
)
from ternary_waring.double_vandermonde_sparse.vandermonde import (  # noqa: E402
    build_double_vandermonde_matrix,
    pq_to_column_index,
)
from ternary_waring.weights import (  # noqa: E402
    decomposition_residual,
    reconstruct_from_affine_points,
)


GLOBAL_SEED = 2060
RESIDUAL_TOL = 1e-8
N_STARTS = 1
PERTURBATION_SCALES = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_attraction_and_termination"
)


@dataclass
class AttractionTerminationResult:
    """One planted-support update and its raw optimizer diagnostics."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty_class: str
    perturbation_scale: float
    initialization_type: str
    n_starts: int
    case_seed: int
    initial_theta_error: float
    initial_moment_residual: float
    initial_polynomial_residual: float
    initial_residual_amplification: float | None
    initial_matching_matrix_condition_number: float
    final_success: bool
    final_moment_residual: float
    final_polynomial_residual: float
    final_residual_amplification: float | None
    final_node_error: float
    final_weight_error: float
    scipy_success: bool
    status: int
    message: str
    termination_category: str
    nfev: int
    njev: int | None
    cost: float
    optimality: float
    active_mask: tuple[int, ...]
    runtime_seconds: float


RESULT_FIELDS = tuple(AttractionTerminationResult.__dataclass_fields__)


def select_failure_cases() -> list[GeneralWaringCase]:
    """Return exactly the six reported failures in their frozen order."""
    manifest = generate_general_waring_pilot_cases(global_seed=GLOBAL_SEED)
    by_id = {case.case_id: case for case in manifest}
    missing = [case_id for case_id in FAILURE_CASE_IDS if case_id not in by_id]
    if missing:
        raise ValueError(f"General-Waring manifest is missing case IDs: {missing}")
    return [by_id[case_id] for case_id in FAILURE_CASE_IDS]


def planted_matching_support(
    case: GeneralWaringCase,
) -> tuple[tuple[int, int], ...]:
    """Return the planted diagonal support, not the full ``r x r`` grid."""
    return tuple((index, index) for index in range(case.planted_term_count))


def initial_nodes(
    case: GeneralWaringCase, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse the prior diagnostic's deterministic perturbation direction."""
    if scale == 0.0:
        return case.beta_values.copy(), case.gamma_values.copy()
    return perturbed_planted_nodes(case, scale)


def _matching_fit(
    case: GeneralWaringCase,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refit diagonal matching weights and return ``A_S, gamma_S, residual``."""
    moments, _ = polynomial_to_moment_vector(case.polynomial)
    matrix, _, _ = build_double_vandermonde_matrix(case.degree, b, c)
    count = case.planted_term_count
    columns = [pq_to_column_index(index, index, count) for index in range(count)]
    active_matrix = matrix[:, columns]
    active_gamma, _, _, _ = np.linalg.lstsq(active_matrix, moments, rcond=None)
    residual = active_matrix @ active_gamma - moments
    return active_matrix, active_gamma, residual


def _polynomial_residual(
    case: GeneralWaringCase,
    b: np.ndarray,
    c: np.ndarray,
    weights: np.ndarray,
) -> float:
    points = [(float(beta), float(gamma)) for beta, gamma in zip(b, c)]
    reconstructed = reconstruct_from_affine_points(
        case.degree,
        points,
        [complex(weight) for weight in weights],
        chart="x",
    )
    return decomposition_residual(case.polynomial, reconstructed)


def _residual_amplification(
    polynomial_residual: float, moment_residual: float
) -> float | None:
    if moment_residual == 0.0:
        return 1.0 if polynomial_residual == 0.0 else None
    return float(polynomial_residual / moment_residual)


def _condition_number(matrix: np.ndarray) -> float:
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values.size == 0 or singular_values[-1] == 0.0:
        return float("inf")
    return float(singular_values[0] / singular_values[-1])


@contextmanager
def capture_least_squares_result() -> Iterator[list[object]]:
    """Observe the raw SciPy result without changing inputs or outputs.

    ``variable_projection`` imports ``least_squares`` into its module namespace,
    so the diagnostic temporarily wraps that exact reference.  The original is
    restored even if optimization raises.
    """
    original = variable_projection_module.least_squares
    captured: list[object] = []

    def observing_least_squares(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    variable_projection_module.least_squares = observing_least_squares
    try:
        yield captured
    finally:
        variable_projection_module.least_squares = original


def termination_category(status: int) -> str:
    """Map SciPy least-squares status codes to explicit stop categories."""
    return {
        0: "max_nfev",
        1: "gtol",
        2: "ftol",
        3: "xtol",
        4: "ftol_and_xtol",
    }.get(int(status), "other")


def _joint_recovery_errors(
    case: GeneralWaringCase,
    b: np.ndarray,
    c: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    """Jointly match affine node pairs, then compare their attached weights."""
    planted = np.column_stack((case.beta_values, case.gamma_values))
    recovered = np.column_stack((b, c))
    costs = np.linalg.norm(planted[:, None, :] - recovered[None, :, :], axis=2)
    planted_indices, recovered_indices = linear_sum_assignment(costs)
    node_error = float(np.max(costs[planted_indices, recovered_indices]))
    aligned_weights = np.empty_like(case.affine_weight_values, dtype=complex)
    aligned_weights[planted_indices] = np.asarray(weights)[recovered_indices]
    weight_error = float(
        np.max(np.abs(aligned_weights - case.affine_weight_values))
    )
    return node_error, weight_error


def run_theta_diagnostic(
    case: GeneralWaringCase,
    scale: float,
) -> AttractionTerminationResult:
    """Run one unchanged VarPro update on the planted matching support."""
    b0, c0 = initial_nodes(case, scale)
    theta0 = np.concatenate((b0, c0))
    planted_theta = np.concatenate((case.beta_values, case.gamma_values))
    active_matrix, initial_gamma, initial_residual = _matching_fit(case, b0, c0)
    initial_moment_residual = float(np.linalg.norm(initial_residual))
    initial_polynomial_residual = _polynomial_residual(
        case, b0, c0, initial_gamma
    )
    moments, _ = polynomial_to_moment_vector(case.polynomial)

    started = time.perf_counter()
    with capture_least_squares_result() as captured:
        result = variable_projection_module.update_bc_variable_projection(
            case.degree,
            b0,
            c0,
            planted_matching_support(case),
            moments,
        )
    runtime = time.perf_counter() - started
    if len(captured) != 1:
        raise RuntimeError(
            "expected exactly one scipy.optimize.least_squares result, "
            f"captured {len(captured)}"
        )
    optimization = captured[0]

    diagonal_weights = np.asarray(
        [result.Gamma[index, index] for index in range(case.planted_term_count)]
    )
    final_polynomial_residual = _polynomial_residual(
        case, result.b, result.c, diagonal_weights
    )
    final_node_error, final_weight_error = _joint_recovery_errors(
        case, result.b, result.c, diagonal_weights
    )
    final_success = bool(
        result.final_residual_norm <= RESIDUAL_TOL
        and final_polynomial_residual <= RESIDUAL_TOL
    )
    raw_njev = getattr(optimization, "njev", None)
    raw_active_mask = np.asarray(
        getattr(optimization, "active_mask", np.zeros_like(theta0)), dtype=int
    )
    return AttractionTerminationResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        perturbation_scale=float(scale),
        initialization_type="planted_exact" if scale == 0.0 else "planted_perturbed",
        n_starts=N_STARTS,
        case_seed=case.case_seed,
        initial_theta_error=float(np.linalg.norm(theta0 - planted_theta)),
        initial_moment_residual=initial_moment_residual,
        initial_polynomial_residual=initial_polynomial_residual,
        initial_residual_amplification=_residual_amplification(
            initial_polynomial_residual, initial_moment_residual
        ),
        initial_matching_matrix_condition_number=_condition_number(active_matrix),
        final_success=final_success,
        final_moment_residual=float(result.final_residual_norm),
        final_polynomial_residual=final_polynomial_residual,
        final_residual_amplification=_residual_amplification(
            final_polynomial_residual, float(result.final_residual_norm)
        ),
        final_node_error=final_node_error,
        final_weight_error=final_weight_error,
        scipy_success=bool(getattr(optimization, "success")),
        status=int(getattr(optimization, "status")),
        message=str(getattr(optimization, "message")),
        termination_category=termination_category(getattr(optimization, "status")),
        nfev=int(getattr(optimization, "nfev")),
        njev=int(raw_njev) if raw_njev is not None else None,
        cost=float(getattr(optimization, "cost")),
        optimality=float(getattr(optimization, "optimality")),
        active_mask=tuple(int(value) for value in raw_active_mask),
        runtime_seconds=float(runtime),
    )


def run_case_diagnostic(
    case: GeneralWaringCase,
) -> list[AttractionTerminationResult]:
    """Run exact plus the four frozen perturbation radii."""
    return [run_theta_diagnostic(case, scale) for scale in PERTURBATION_SCALES]


def classify_case_results(
    records: Sequence[AttractionTerminationResult],
) -> dict[str, object]:
    """Classify independent, diagnostic indicators without changing solvers."""
    if not records:
        raise ValueError("at least one diagnostic record is required")
    by_scale = {record.perturbation_scale: record for record in records}
    exact = by_scale.get(0.0)
    perturbed = [record for record in records if record.perturbation_scale > 0.0]
    successful_scales = [
        record.perturbation_scale for record in perturbed if record.final_success
    ]
    largest_successful = max(successful_scales) if successful_scales else 0.0
    failed_perturbations = [record for record in perturbed if not record.final_success]
    amplifications = [
        record.final_residual_amplification
        for record in records
        if record.final_residual_amplification is not None
        and np.isfinite(record.final_residual_amplification)
    ]
    normal_stops_above_tolerance = any(
        record.scipy_success
        and not record.final_success
        and record.termination_category
        in {"ftol", "xtol", "gtol", "ftol_and_xtol"}
        for record in records
    )
    max_condition = max(
        record.initial_matching_matrix_condition_number for record in records
    )
    return {
        "largest_successful_perturbation_scale": largest_successful,
        "global_initialization_sensitive": bool(
            exact is not None and exact.final_success and failed_perturbations
        ),
        "narrow_local_basin": bool(
            exact is not None and exact.final_success and largest_successful < 1e-1
        ),
        "vandermonde_conditioning_sensitive": bool(
            failed_perturbations and max_condition >= 1e6
        ),
        "high_degree_residual_amplification": bool(
            records[0].degree >= 12 and amplifications and max(amplifications) >= 10.0
        ),
        "optimizer_stopping_sensitive": normal_stops_above_tolerance,
    }


def _finite_median(values: Sequence[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(statistics.median(finite)) if finite else None


def summarize_results(
    cases: Sequence[GeneralWaringCase],
    records: Sequence[AttractionTerminationResult],
) -> dict[str, object]:
    """Summarize basin radii, stop reasons, and residual amplification."""
    classifications = {
        case.case_id: classify_case_results(
            [record for record in records if record.case_id == case.case_id]
        )
        for case in cases
    }
    categories = sorted({record.termination_category for record in records})
    by_scale: dict[str, object] = {}
    for scale in PERTURBATION_SCALES:
        selected = [record for record in records if record.perturbation_scale == scale]
        by_scale[f"{scale:.0e}"] = {
            "count": len(selected),
            "success_count": sum(record.final_success for record in selected),
            "median_initial_moment_residual": _finite_median(
                [record.initial_moment_residual for record in selected]
            ),
            "median_initial_polynomial_residual": _finite_median(
                [record.initial_polynomial_residual for record in selected]
            ),
            "median_final_moment_residual": _finite_median(
                [record.final_moment_residual for record in selected]
            ),
            "median_final_polynomial_residual": _finite_median(
                [record.final_polynomial_residual for record in selected]
            ),
            "median_final_residual_amplification": _finite_median(
                [record.final_residual_amplification for record in selected]
            ),
        }
    d12_r1 = [
        asdict(record)
        for record in records
        if record.case_id == "general_waring_v1_d12_r01_normal_i0000"
    ]
    return {
        "global_seed": GLOBAL_SEED,
        "residual_tol": RESIDUAL_TOL,
        "n_starts": N_STARTS,
        "perturbation_scales": PERTURBATION_SCALES,
        "case_count": len(cases),
        "result_count": len(records),
        "classifications": classifications,
        "classification_counts": {
            label: sum(bool(flags[label]) for flags in classifications.values())
            for label in (
                "global_initialization_sensitive",
                "narrow_local_basin",
                "vandermonde_conditioning_sensitive",
                "high_degree_residual_amplification",
                "optimizer_stopping_sensitive",
            )
        },
        "termination_category_counts": {
            category: sum(
                record.termination_category == category for record in records
            )
            for category in categories
        },
        "by_perturbation_scale": by_scale,
        "d12_r1": d12_r1,
        "total_runtime_seconds": float(sum(record.runtime_seconds for record in records)),
    }


def _csv_value(value: object) -> object:
    if isinstance(value, tuple):
        return json.dumps(value, separators=(",", ":"))
    return value


def write_results_csv(
    records: Sequence[AttractionTerminationResult], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {key: _csv_value(value) for key, value in asdict(record).items()}
            )


def write_summary(summary: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose local attraction and least-squares termination."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=positive_worker_count, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = select_failure_cases()
    def report(completed, total, case, case_records):
        print(f"[{completed}/{total}] {case.case_id}")
        print(f"  {classify_case_results(case_records)}")

    grouped_records = run_case_tasks_in_order(
        cases, run_case_diagnostic, workers=args.workers, progress=report
    )
    records = [record for case_records in grouped_records for record in case_records]
    output_dir = args.output_dir.resolve()
    write_results_csv(records, output_dir / "results.csv")
    summary = summarize_results(cases, records)
    summary["workers"] = args.workers
    write_summary(summary, output_dir / "summary.json")
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
