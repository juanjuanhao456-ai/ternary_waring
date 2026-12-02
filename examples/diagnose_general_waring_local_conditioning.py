"""Measure local VarPro conditioning for six general-Waring pilot failures.

This is an external diagnostic only.  It evaluates the planted diagonal
matching support at exact and deterministically perturbed node parameters;
every residual evaluation independently refits the active Gamma weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from scipy.optimize._numdiff import approx_derivative


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from _double_vandermonde_case_parallel import (  # noqa: E402
    positive_worker_count,
    run_case_tasks_in_order,
)

from diagnose_general_waring_pilot_failures import (  # noqa: E402
    FAILURE_CASE_IDS,
    PERTURBATION_SCALE,
    perturbed_planted_nodes,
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


GLOBAL_SEED = 2060
FINITE_DIFFERENCE_REL_STEP = None
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_local_conditioning"
)


@dataclass(frozen=True)
class MatrixConditionMetrics:
    """SVD-derived diagnostics with the numerical-rank threshold exposed."""

    shape: tuple[int, int]
    singular_values: tuple[float, ...]
    sigma_max: float
    sigma_min: float
    condition_number: float
    numerical_rank: int
    rank_tolerance: float
    column_norms: tuple[float, ...]


@dataclass
class LocalConditioningResult:
    """Condition diagnostics for one case and one theta state."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty_class: str
    theta_state: str
    matching_support: tuple[tuple[int, int], ...]
    theta: tuple[float, ...]
    projected_residual_norm: float
    max_abs_beta: float
    max_abs_gamma: float
    min_projective_separation: float | None
    jacobian_2point_shape: tuple[int, int]
    jacobian_2point_singular_values: tuple[float, ...]
    jacobian_2point_sigma_max: float
    jacobian_2point_sigma_min: float
    jacobian_2point_condition_number: float
    jacobian_2point_numerical_rank: int
    jacobian_2point_rank_tolerance: float
    jacobian_2point_column_norms: tuple[float, ...]
    jacobian_3point_shape: tuple[int, int]
    jacobian_3point_singular_values: tuple[float, ...]
    jacobian_3point_sigma_max: float
    jacobian_3point_sigma_min: float
    jacobian_3point_condition_number: float
    jacobian_3point_numerical_rank: int
    jacobian_3point_rank_tolerance: float
    jacobian_3point_column_norms: tuple[float, ...]
    matching_matrix_shape: tuple[int, int]
    matching_matrix_singular_values: tuple[float, ...]
    matching_matrix_sigma_max: float
    matching_matrix_sigma_min: float
    matching_matrix_condition_number: float
    matching_matrix_numerical_rank: int
    matching_matrix_rank_tolerance: float
    matching_matrix_column_norms: tuple[float, ...]
    jacobian_relative_difference: float
    condition_number_ratio: float


RESULT_FIELDS = tuple(LocalConditioningResult.__dataclass_fields__)


def select_failure_cases() -> list[GeneralWaringCase]:
    """Select exactly the six reported failures from the official manifest."""
    manifest = generate_general_waring_pilot_cases(global_seed=GLOBAL_SEED)
    by_id = {case.case_id: case for case in manifest}
    missing = [case_id for case_id in FAILURE_CASE_IDS if case_id not in by_id]
    if missing:
        raise ValueError(f"General-Waring manifest is missing case IDs: {missing}")
    return [by_id[case_id] for case_id in FAILURE_CASE_IDS]


def planted_matching_support(
    case: GeneralWaringCase,
) -> tuple[tuple[int, int], ...]:
    """Return only the planted diagonal matching support, never the full grid."""
    return tuple(
        (index, index) for index in range(case.planted_term_count)
    )


def _matching_matrix(
    case: GeneralWaringCase,
    theta: np.ndarray,
) -> np.ndarray:
    count = case.planted_term_count
    b = theta[:count]
    c = theta[count:]
    matrix, _, _ = build_double_vandermonde_matrix(case.degree, b, c)
    active_columns = [
        pq_to_column_index(p, q, count)
        for p, q in planted_matching_support(case)
    ]
    return matrix[:, active_columns]


def make_projected_residual(
    case: GeneralWaringCase,
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a residual that refits matching Gamma on every invocation."""
    moments, _ = polynomial_to_moment_vector(case.polynomial)

    def projected_residual(theta: np.ndarray) -> np.ndarray:
        active_matrix = _matching_matrix(case, np.asarray(theta, dtype=float))
        active_gamma, _, _, _ = np.linalg.lstsq(
            active_matrix, moments, rcond=None
        )
        residual = active_matrix @ active_gamma - moments
        return np.asarray(residual.real, dtype=float)

    return projected_residual


def finite_difference_jacobians(
    residual: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fixed-rule SciPy 2-point and centered 3-point Jacobians."""
    two_point = approx_derivative(
        residual,
        theta,
        method="2-point",
        rel_step=FINITE_DIFFERENCE_REL_STEP,
    )
    three_point = approx_derivative(
        residual,
        theta,
        method="3-point",
        rel_step=FINITE_DIFFERENCE_REL_STEP,
    )
    return np.atleast_2d(two_point), np.atleast_2d(three_point)


def matrix_condition_metrics(matrix: np.ndarray) -> MatrixConditionMetrics:
    """Compute transparent SVD, rank tolerance, and column-scale metrics."""
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2:
        raise ValueError("condition diagnostics require a two-dimensional matrix")
    singular_values = np.linalg.svd(array, compute_uv=False)
    sigma_max = float(singular_values[0]) if singular_values.size else 0.0
    sigma_min = float(singular_values[-1]) if singular_values.size else 0.0
    tolerance = float(
        max(array.shape, default=0) * np.finfo(float).eps * sigma_max
    )
    numerical_rank = int(np.count_nonzero(singular_values > tolerance))
    condition_number = (
        float(sigma_max / sigma_min) if sigma_min > 0.0 else float("inf")
    )
    return MatrixConditionMetrics(
        shape=(int(array.shape[0]), int(array.shape[1])),
        singular_values=tuple(float(value) for value in singular_values),
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        condition_number=condition_number,
        numerical_rank=numerical_rank,
        rank_tolerance=tolerance,
        column_norms=tuple(float(value) for value in np.linalg.norm(array, axis=0)),
    )


def _projective_separation(case: GeneralWaringCase) -> float | None:
    factors = np.column_stack((case.a_values, case.b_values, case.c_values))
    if len(factors) < 2:
        return None
    return min(
        float(min(np.linalg.norm(left - right), np.linalg.norm(left + right)))
        for index, left in enumerate(factors)
        for right in factors[index + 1 :]
    )


def _condition_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return float("inf")
    if np.isinf(numerator) and np.isinf(denominator):
        return 1.0
    return float(numerator / denominator)


def diagnose_theta(
    case: GeneralWaringCase,
    theta_state: str,
    b: np.ndarray,
    c: np.ndarray,
) -> LocalConditioningResult:
    """Compute residual, matching-matrix, and Jacobian diagnostics."""
    theta = np.concatenate((np.asarray(b, dtype=float), np.asarray(c, dtype=float)))
    residual = make_projected_residual(case)
    projected = residual(theta)
    matching_matrix = _matching_matrix(case, theta)
    jacobian_2point, jacobian_3point = finite_difference_jacobians(
        residual, theta
    )
    two = matrix_condition_metrics(jacobian_2point)
    three = matrix_condition_metrics(jacobian_3point)
    matching = matrix_condition_metrics(matching_matrix)
    relative_difference = float(
        np.linalg.norm(jacobian_2point - jacobian_3point)
        / max(np.linalg.norm(jacobian_3point), np.finfo(float).eps)
    )
    return LocalConditioningResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        theta_state=theta_state,
        matching_support=planted_matching_support(case),
        theta=tuple(float(value) for value in theta),
        projected_residual_norm=float(np.linalg.norm(projected)),
        max_abs_beta=float(np.max(np.abs(case.beta_values))),
        max_abs_gamma=float(np.max(np.abs(case.gamma_values))),
        min_projective_separation=_projective_separation(case),
        jacobian_2point_shape=two.shape,
        jacobian_2point_singular_values=two.singular_values,
        jacobian_2point_sigma_max=two.sigma_max,
        jacobian_2point_sigma_min=two.sigma_min,
        jacobian_2point_condition_number=two.condition_number,
        jacobian_2point_numerical_rank=two.numerical_rank,
        jacobian_2point_rank_tolerance=two.rank_tolerance,
        jacobian_2point_column_norms=two.column_norms,
        jacobian_3point_shape=three.shape,
        jacobian_3point_singular_values=three.singular_values,
        jacobian_3point_sigma_max=three.sigma_max,
        jacobian_3point_sigma_min=three.sigma_min,
        jacobian_3point_condition_number=three.condition_number,
        jacobian_3point_numerical_rank=three.numerical_rank,
        jacobian_3point_rank_tolerance=three.rank_tolerance,
        jacobian_3point_column_norms=three.column_norms,
        matching_matrix_shape=matching.shape,
        matching_matrix_singular_values=matching.singular_values,
        matching_matrix_sigma_max=matching.sigma_max,
        matching_matrix_sigma_min=matching.sigma_min,
        matching_matrix_condition_number=matching.condition_number,
        matching_matrix_numerical_rank=matching.numerical_rank,
        matching_matrix_rank_tolerance=matching.rank_tolerance,
        matching_matrix_column_norms=matching.column_norms,
        jacobian_relative_difference=relative_difference,
        condition_number_ratio=_condition_ratio(
            two.condition_number, three.condition_number
        ),
    )


def diagnose_case(case: GeneralWaringCase) -> list[LocalConditioningResult]:
    """Diagnose exact and the previously frozen 1e-2 perturbation."""
    perturbed_b, perturbed_c = perturbed_planted_nodes(
        case, PERTURBATION_SCALE
    )
    return [
        diagnose_theta(
            case, "exact", case.beta_values.copy(), case.gamma_values.copy()
        ),
        diagnose_theta(case, "perturbed_1e-2", perturbed_b, perturbed_c),
    ]


def _finite_values(
    records: Sequence[LocalConditioningResult], attribute: str
) -> list[float]:
    values = []
    for record in records:
        value = getattr(record, attribute)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    return values


def _summarize_group(
    records: Sequence[LocalConditioningResult],
) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {"count": len(records)}
    for attribute in (
        "projected_residual_norm",
        "jacobian_2point_condition_number",
        "jacobian_3point_condition_number",
        "matching_matrix_condition_number",
        "jacobian_relative_difference",
        "condition_number_ratio",
    ):
        values = _finite_values(records, attribute)
        summary[f"median_{attribute}"] = (
            float(statistics.median(values)) if values else None
        )
        summary[f"max_{attribute}"] = max(values) if values else None
    return summary


def summarize_results(
    records: Sequence[LocalConditioningResult],
) -> dict[str, object]:
    """Compare exact/perturbed, degree, and difficulty populations."""
    def grouped(attribute: str) -> dict[str, object]:
        keys = sorted({getattr(record, attribute) for record in records})
        return {
            str(key): _summarize_group(
                [record for record in records if getattr(record, attribute) == key]
            )
            for key in keys
        }

    d12_r1 = next(
        (
            record
            for record in records
            if record.case_id == "general_waring_v1_d12_r01_normal_i0000"
            and record.theta_state == "exact"
        ),
        None,
    )
    return {
        "global_seed": GLOBAL_SEED,
        "case_count": len({record.case_id for record in records}),
        "theta_state_count": len(records),
        "finite_difference": {
            "two_point_method": "scipy approx_derivative 2-point",
            "three_point_method": "scipy approx_derivative 3-point centered",
            "rel_step": FINITE_DIFFERENCE_REL_STEP,
        },
        "overall": _summarize_group(records),
        "by_theta_state": grouped("theta_state"),
        "by_degree": grouped("degree"),
        "by_difficulty": grouped("difficulty_class"),
        "d12_r1_exact": (
            {
                "beta": d12_r1.theta[0],
                "gamma": d12_r1.theta[1],
                "jacobian_2point_column_norms": (
                    d12_r1.jacobian_2point_column_norms
                ),
                "jacobian_3point_column_norms": (
                    d12_r1.jacobian_3point_column_norms
                ),
                "jacobian_2point_sigma_max": (
                    d12_r1.jacobian_2point_sigma_max
                ),
                "jacobian_2point_sigma_min": (
                    d12_r1.jacobian_2point_sigma_min
                ),
                "jacobian_2point_condition_number": (
                    d12_r1.jacobian_2point_condition_number
                ),
                "jacobian_3point_sigma_max": (
                    d12_r1.jacobian_3point_sigma_max
                ),
                "jacobian_3point_sigma_min": (
                    d12_r1.jacobian_3point_sigma_min
                ),
                "jacobian_3point_condition_number": (
                    d12_r1.jacobian_3point_condition_number
                ),
            }
            if d12_r1 is not None
            else None
        ),
    }


def _csv_value(value: object) -> object:
    if isinstance(value, tuple):
        return json.dumps(value, separators=(",", ":"))
    return value


def write_results_csv(
    records: Sequence[LocalConditioningResult], path: Path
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
        description="Diagnose local conditioning in six general-Waring failures."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=positive_worker_count, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = select_failure_cases()
    def report(completed, total, case, _):
        print(f"[{completed}/{total}] {case.case_id}")

    grouped_records = run_case_tasks_in_order(
        cases, diagnose_case, workers=args.workers, progress=report
    )
    records = [record for case_records in grouped_records for record in case_records]
    output_dir = args.output_dir.resolve()
    write_results_csv(records, output_dir / "results.csv")
    summary = summarize_results(records)
    summary["workers"] = args.workers
    write_summary(summary, output_dir / "summary.json")
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
