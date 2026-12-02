"""Test only ``gtol`` sensitivity on six general-Waring pilot failures.

The experiment keeps each polynomial, planted diagonal support, starting
nodes, projected residual, finite-difference Jacobian, and all other SciPy
least-squares settings fixed.  Only ``gtol`` varies across 1e-8, 1e-10, and
1e-12.  This module is diagnostic tooling and does not modify the solver.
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
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import least_squares


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from _double_vandermonde_case_parallel import (  # noqa: E402
    positive_worker_count,
    run_case_tasks_in_order,
)

from diagnose_general_waring_attraction_and_termination import (  # noqa: E402
    FAILURE_CASE_IDS,
    GLOBAL_SEED,
    RESIDUAL_TOL,
    _joint_recovery_errors,
    _matching_fit,
    _polynomial_residual,
    initial_nodes,
    select_failure_cases,
    termination_category,
)
from ternary_waring.double_vandermonde_sparse.general_waring_cases import (  # noqa: E402
    GeneralWaringCase,
)
from ternary_waring.double_vandermonde_sparse.moments import (  # noqa: E402
    polynomial_to_moment_vector,
)


GTOL_VALUES = (1e-8, 1e-10, 1e-12)
PERTURBATION_SCALES = (0.0, 1e-4, 1e-3, 1e-2)
METHOD = "trf"
JAC = "2-point"
FTOL = 1e-8
XTOL = 1e-8
MAX_NFEV = None
MATERIAL_IMPROVEMENT_FACTOR = 0.9
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_gtol_sensitivity"
)


@dataclass
class GtolSensitivityResult:
    """One fixed-initialization run at one gradient tolerance."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty_class: str
    case_seed: int
    perturbation_scale: float
    gtol: float
    initial_moment_residual: float
    final_success: bool
    final_moment_residual: float
    final_polynomial_residual: float
    final_node_error: float
    final_weight_error: float
    status: int
    message: str
    termination_category: str
    nfev: int
    njev: int | None
    cost: float
    optimality: float
    runtime_seconds: float
    polynomial_to_moment_residual_ratio: float | None


RESULT_FIELDS = tuple(GtolSensitivityResult.__dataclass_fields__)


def least_squares_options(gtol: float) -> dict[str, object]:
    """Return the frozen baseline configuration with only ``gtol`` variable.

    ``x_scale`` and ``diff_step`` are deliberately omitted, preserving their
    current SciPy defaults.  ``max_nfev=None`` preserves SciPy's existing
    dimension-dependent evaluation limit.
    """
    if float(gtol) not in GTOL_VALUES:
        raise ValueError(f"gtol must be one of {GTOL_VALUES}")
    return {
        "method": METHOD,
        "jac": JAC,
        "ftol": FTOL,
        "xtol": XTOL,
        "gtol": float(gtol),
        "max_nfev": MAX_NFEV,
    }


def experiment_matrix() -> tuple[tuple[float, float], ...]:
    """Return the deterministic 4-initialization by 3-gtol matrix."""
    return tuple(
        (scale, gtol)
        for scale in PERTURBATION_SCALES
        for gtol in GTOL_VALUES
    )


def make_optimizer_residual(
    case: GeneralWaringCase,
) -> Callable[[np.ndarray], np.ndarray]:
    """Create the real VarPro residual, refitting Gamma on every call."""
    count = case.planted_term_count

    def optimizer_residual(theta: np.ndarray) -> np.ndarray:
        b = np.asarray(theta[:count], dtype=float)
        c = np.asarray(theta[count : 2 * count], dtype=float)
        _, _, residual = _matching_fit(case, b, c)
        return np.asarray(residual.real, dtype=float)

    return optimizer_residual


def _residual_ratio(
    polynomial_residual: float, moment_residual: float
) -> float | None:
    if moment_residual == 0.0:
        return 1.0 if polynomial_residual == 0.0 else None
    return float(polynomial_residual / moment_residual)


def run_gtol_diagnostic(
    case: GeneralWaringCase,
    perturbation_scale: float,
    gtol: float,
    *,
    initial_b: np.ndarray | None = None,
    initial_c: np.ndarray | None = None,
) -> GtolSensitivityResult:
    """Run one controlled projected least-squares optimization."""
    if initial_b is None or initial_c is None:
        initial_b, initial_c = initial_nodes(case, perturbation_scale)
    b0 = np.asarray(initial_b, dtype=float).copy()
    c0 = np.asarray(initial_c, dtype=float).copy()
    theta0 = np.concatenate((b0, c0))
    _, _, initial_residual = _matching_fit(case, b0, c0)
    initial_moment_residual = float(np.linalg.norm(initial_residual))
    optimizer_residual = make_optimizer_residual(case)

    started = time.perf_counter()
    optimization = least_squares(
        optimizer_residual,
        theta0,
        **least_squares_options(gtol),
    )
    runtime = time.perf_counter() - started

    count = case.planted_term_count
    final_b = np.asarray(optimization.x[:count], dtype=float)
    final_c = np.asarray(optimization.x[count : 2 * count], dtype=float)
    _, final_gamma, final_residual = _matching_fit(case, final_b, final_c)
    final_moment_residual = float(np.linalg.norm(final_residual))
    final_polynomial_residual = _polynomial_residual(
        case, final_b, final_c, final_gamma
    )
    final_node_error, final_weight_error = _joint_recovery_errors(
        case, final_b, final_c, final_gamma
    )
    raw_njev = getattr(optimization, "njev", None)
    return GtolSensitivityResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        case_seed=case.case_seed,
        perturbation_scale=float(perturbation_scale),
        gtol=float(gtol),
        initial_moment_residual=initial_moment_residual,
        final_success=bool(
            final_moment_residual <= RESIDUAL_TOL
            and final_polynomial_residual <= RESIDUAL_TOL
        ),
        final_moment_residual=final_moment_residual,
        final_polynomial_residual=final_polynomial_residual,
        final_node_error=final_node_error,
        final_weight_error=final_weight_error,
        status=int(optimization.status),
        message=str(optimization.message),
        termination_category=termination_category(optimization.status),
        nfev=int(optimization.nfev),
        njev=int(raw_njev) if raw_njev is not None else None,
        cost=float(optimization.cost),
        optimality=float(optimization.optimality),
        runtime_seconds=float(runtime),
        polynomial_to_moment_residual_ratio=_residual_ratio(
            final_polynomial_residual, final_moment_residual
        ),
    )


def run_case_diagnostic(case: GeneralWaringCase) -> list[GtolSensitivityResult]:
    """Use exactly the same initial theta for all three gtols at each radius."""
    results: list[GtolSensitivityResult] = []
    for scale in PERTURBATION_SCALES:
        initial_b, initial_c = initial_nodes(case, scale)
        for gtol in GTOL_VALUES:
            results.append(
                run_gtol_diagnostic(
                    case,
                    scale,
                    gtol,
                    initial_b=initial_b,
                    initial_c=initial_c,
                )
            )
    return results


def _materially_improved(
    baseline: GtolSensitivityResult,
    candidate: GtolSensitivityResult,
) -> bool:
    """Require at least a 10% reduction in either final residual."""
    return bool(
        candidate.final_moment_residual
        < MATERIAL_IMPROVEMENT_FACTOR * baseline.final_moment_residual
        or candidate.final_polynomial_residual
        < MATERIAL_IMPROVEMENT_FACTOR * baseline.final_polynomial_residual
    )


def classify_case_results(
    records: Sequence[GtolSensitivityResult],
) -> dict[str, bool]:
    """Compare stricter gtols against the matching baseline initialization."""
    by_key = {
        (record.perturbation_scale, record.gtol): record for record in records
    }
    expected = set(experiment_matrix())
    if set(by_key) != expected:
        raise ValueError("records must contain the complete 4 x 3 experiment matrix")

    rescued_1e10 = False
    rescued_1e12 = False
    improved_without_success = False
    for scale in PERTURBATION_SCALES:
        baseline = by_key[(scale, 1e-8)]
        tighter_1e10 = by_key[(scale, 1e-10)]
        tighter_1e12 = by_key[(scale, 1e-12)]
        rescued_1e10 |= bool(not baseline.final_success and tighter_1e10.final_success)
        rescued_1e12 |= bool(not baseline.final_success and tighter_1e12.final_success)
        for candidate in (tighter_1e10, tighter_1e12):
            improved_without_success |= bool(
                not baseline.final_success
                and not candidate.final_success
                and _materially_improved(baseline, candidate)
            )
    return {
        "gtol_1e10_rescued": rescued_1e10,
        "gtol_1e12_rescued": rescued_1e12,
        "residual_improved_without_success": improved_without_success,
        "no_material_improvement": not (
            rescued_1e10 or rescued_1e12 or improved_without_success
        ),
    }


def _finite_median(values: Sequence[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(statistics.median(finite)) if finite else None


def summarize_results(
    cases: Sequence[GeneralWaringCase],
    records: Sequence[GtolSensitivityResult],
) -> dict[str, object]:
    """Summarize rescues, residual changes, stops, and runtime by gtol."""
    classifications = {
        case.case_id: classify_case_results(
            [record for record in records if record.case_id == case.case_id]
        )
        for case in cases
    }
    by_gtol: dict[str, object] = {}
    for gtol in GTOL_VALUES:
        selected = [record for record in records if record.gtol == gtol]
        by_gtol[f"{gtol:.0e}"] = {
            "count": len(selected),
            "success_count": sum(record.final_success for record in selected),
            "median_moment_residual": _finite_median(
                [record.final_moment_residual for record in selected]
            ),
            "median_polynomial_residual": _finite_median(
                [record.final_polynomial_residual for record in selected]
            ),
            "median_polynomial_to_moment_residual_ratio": _finite_median(
                [record.polynomial_to_moment_residual_ratio for record in selected]
            ),
            "median_nfev": _finite_median([record.nfev for record in selected]),
            "median_runtime_seconds": _finite_median(
                [record.runtime_seconds for record in selected]
            ),
        }
    return {
        "global_seed": GLOBAL_SEED,
        "case_count": len(cases),
        "result_count": len(records),
        "residual_tol": RESIDUAL_TOL,
        "perturbation_scales": PERTURBATION_SCALES,
        "gtol_values": GTOL_VALUES,
        "least_squares_fixed_configuration": {
            "method": METHOD,
            "jac": JAC,
            "ftol": FTOL,
            "xtol": XTOL,
            "x_scale": "scipy_default",
            "diff_step": "scipy_default",
            "max_nfev": "scipy_default",
        },
        "classifications": classifications,
        "classification_counts": {
            label: sum(bool(flags[label]) for flags in classifications.values())
            for label in (
                "gtol_1e10_rescued",
                "gtol_1e12_rescued",
                "residual_improved_without_success",
                "no_material_improvement",
            )
        },
        "by_gtol": by_gtol,
        "total_runtime_seconds": float(sum(record.runtime_seconds for record in records)),
    }


def _write_results_csv(
    records: Sequence[GtolSensitivityResult], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def _write_summary(summary: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose general-Waring sensitivity to SciPy gtol only."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=positive_worker_count, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = select_failure_cases()
    def report(completed, total, case, case_results):
        print(f"[{completed}/{total}] {case.case_id}")
        print(f"  {classify_case_results(case_results)}")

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
