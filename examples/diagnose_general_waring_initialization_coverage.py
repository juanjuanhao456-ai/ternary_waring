"""Diagnose initialization coverage for two remaining general-Waring cases.

The diagnostic uses the formal automatic initializer on the planted matching
``r x r`` grid.  It generates the complete 64-start list once, executes every
start at most once through the existing fixed-grid polynomial solver, and then
summarizes the cumulative 8/16/32/64 prefixes offline.  No solver or
initialization mathematics is modified.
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
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from _double_vandermonde_case_parallel import (  # noqa: E402
    positive_worker_count,
    run_case_tasks_in_order,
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
RESIDUAL_TOL = 1e-8
OPTIMIZER_GTOL = 1e-12
INIT_SCALE = 1.0
START_COUNTS = (8, 16, 32, 64)
REMAINING_FAILURE_CASE_IDS = (
    "general_waring_v1_d12_r04_closer_linear_forms_i0000",
    "general_waring_v1_d15_r03_normal_i0000",
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_initialization_coverage"
)


@dataclass
class InitializationCoverageResult:
    """One generated initialization and its unchanged solver outcome."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty_class: str
    case_seed: int
    start_index: int
    initial_b: tuple[float, ...]
    initial_c: tuple[float, ...]
    initial_b_error: float
    initial_c_error: float
    joint_node_error: float
    success: bool
    final_nnz: int
    moment_residual: float
    polynomial_residual: float | None
    final_node_error: float | None
    runtime_seconds: float


@dataclass
class InitializationCoverageStage:
    """Offline summary for one cumulative prefix of the 64 starts."""

    case_id: str
    cumulative_starts: int
    minimum_initial_joint_node_error: float
    median_initial_joint_node_error: float
    best_final_moment_residual: float
    best_final_polynomial_residual: float | None
    success: bool
    first_success_start_index: int | None
    best_start_index: int
    rank_lower_bound: int
    certified_success: bool


@dataclass
class AutoMN64Result:
    """Formal guided auto-grid result using the complete 64-start budget."""

    case_id: str
    success: bool
    selected_m: int
    selected_n: int
    recovered_nnz: int
    moment_residual: float
    polynomial_residual: float | None
    evaluated_grid_count: int
    rank_lower_bound: int
    certified_optimal: bool
    runtime_seconds: float


START_RESULT_FIELDS = tuple(InitializationCoverageResult.__dataclass_fields__)
STAGE_RESULT_FIELDS = tuple(InitializationCoverageStage.__dataclass_fields__)
AUTO_MN_RESULT_FIELDS = tuple(AutoMN64Result.__dataclass_fields__)


def select_remaining_failure_cases() -> list[GeneralWaringCase]:
    """Return exactly the two gtol=1e-12 failures in stable order."""
    manifest = generate_general_waring_pilot_cases(global_seed=GLOBAL_SEED)
    by_id = {case.case_id: case for case in manifest}
    missing = [case_id for case_id in REMAINING_FAILURE_CASE_IDS if case_id not in by_id]
    if missing:
        raise ValueError(f"General-Waring manifest is missing case IDs: {missing}")
    return [by_id[case_id] for case_id in REMAINING_FAILURE_CASE_IDS]


def _optimal_set_error(planted: np.ndarray, candidate: np.ndarray) -> float:
    """Return the maximum absolute error under an optimal permutation."""
    planted = np.asarray(planted, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if planted.shape != candidate.shape or planted.ndim != 1:
        raise ValueError("planted and candidate nodes must have equal 1D shapes")
    costs = np.abs(planted[:, None] - candidate[None, :])
    planted_indices, candidate_indices = linear_sum_assignment(costs)
    return float(np.max(costs[planted_indices, candidate_indices], initial=0.0))


def initialization_errors(
    case: GeneralWaringCase,
    initial_b: np.ndarray,
    initial_c: np.ndarray,
) -> tuple[float, float, float]:
    """Match the b/c node sets independently and combine their max errors."""
    b_error = _optimal_set_error(case.beta_values, initial_b)
    c_error = _optimal_set_error(case.gamma_values, initial_c)
    return b_error, c_error, float(np.hypot(b_error, c_error))


def final_node_error(case: GeneralWaringCase, result: object) -> float | None:
    """Return the same set-based joint node error when dimensions permit."""
    b = np.asarray(result.b)
    c = np.asarray(result.c)
    count = case.planted_term_count
    if b.shape != (count,) or c.shape != (count,):
        return None
    _, _, joint_error = initialization_errors(case, b, c)
    return joint_error


def assert_initialization_prefix_consistency(case: GeneralWaringCase) -> None:
    """Assert 8/16/32 starts are exact prefixes of the 64-start list."""
    count = case.planted_term_count
    starts_64 = generate_initial_bc(
        count,
        count,
        n_starts=START_COUNTS[-1],
        seed=case.case_seed,
        scale=INIT_SCALE,
    )
    for prefix_count in START_COUNTS[:-1]:
        prefix = generate_initial_bc(
            count,
            count,
            n_starts=prefix_count,
            seed=case.case_seed,
            scale=INIT_SCALE,
        )
        for index, (expected_b, expected_c) in enumerate(prefix):
            actual_b, actual_c = starts_64[index]
            np.testing.assert_array_equal(actual_b, expected_b)
            np.testing.assert_array_equal(actual_c, expected_c)


def _run_initialization(
    case: GeneralWaringCase,
    start_index: int,
    initial_b: np.ndarray,
    initial_c: np.ndarray,
) -> InitializationCoverageResult:
    """Execute one formal initialization through the existing solver."""
    b_error, c_error, joint_error = initialization_errors(
        case, initial_b, initial_c
    )
    started = time.perf_counter()
    result = solve_double_vandermonde_polynomial(
        case.polynomial,
        initial_b,
        initial_c,
        residual_tol=RESIDUAL_TOL,
        n_starts=1,
        seed=case.case_seed,
        optimizer_gtol=OPTIMIZER_GTOL,
    )
    runtime = time.perf_counter() - started
    return InitializationCoverageResult(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        case_seed=case.case_seed,
        start_index=start_index,
        initial_b=tuple(float(value) for value in initial_b),
        initial_c=tuple(float(value) for value in initial_c),
        initial_b_error=b_error,
        initial_c_error=c_error,
        joint_node_error=joint_error,
        success=bool(result.success),
        final_nnz=int(result.nnz),
        moment_residual=float(result.residual_norm),
        polynomial_residual=(
            float(result.polynomial_residual)
            if result.polynomial_residual is not None
            else None
        ),
        final_node_error=final_node_error(case, result),
        runtime_seconds=float(runtime),
    )


def _candidate_key(record: InitializationCoverageResult) -> tuple[object, ...]:
    if record.success:
        return (0, record.final_nnz, record.moment_residual)
    return (1, record.moment_residual)


def summarize_prefix(
    records: Sequence[InitializationCoverageResult],
    cumulative_starts: int,
    rank_lower_bound: int,
) -> InitializationCoverageStage:
    """Summarize a cumulative prefix using the current fixed-grid selection."""
    prefix = list(records[:cumulative_starts])
    if len(prefix) != cumulative_starts:
        raise ValueError("records do not contain the requested cumulative prefix")
    if [record.start_index for record in prefix] != list(range(cumulative_starts)):
        raise ValueError("start records must be unique and in canonical index order")
    best = min(prefix, key=_candidate_key)
    successful = [record for record in prefix if record.success]
    first_success = successful[0].start_index if successful else None
    polynomial_values = [
        record.polynomial_residual
        for record in prefix
        if record.polynomial_residual is not None
    ]
    return InitializationCoverageStage(
        case_id=prefix[0].case_id,
        cumulative_starts=cumulative_starts,
        minimum_initial_joint_node_error=float(
            min(record.joint_node_error for record in prefix)
        ),
        median_initial_joint_node_error=float(
            statistics.median(record.joint_node_error for record in prefix)
        ),
        best_final_moment_residual=float(
            min(record.moment_residual for record in prefix)
        ),
        best_final_polynomial_residual=(
            float(min(polynomial_values)) if polynomial_values else None
        ),
        success=bool(successful),
        first_success_start_index=first_success,
        best_start_index=best.start_index,
        rank_lower_bound=int(rank_lower_bound),
        certified_success=any(
            record.success and record.final_nnz == rank_lower_bound
            for record in prefix
        ),
    )


def run_case_coverage(
    case: GeneralWaringCase,
) -> tuple[
    list[InitializationCoverageResult],
    list[InitializationCoverageStage],
    AutoMN64Result,
]:
    """Run 64 unique starts once and derive all cumulative stage summaries."""
    assert_initialization_prefix_consistency(case)
    count = case.planted_term_count
    starts = generate_initial_bc(
        count,
        count,
        n_starts=START_COUNTS[-1],
        seed=case.case_seed,
        scale=INIT_SCALE,
    )
    records = [
        _run_initialization(case, index, initial_b, initial_c)
        for index, (initial_b, initial_c) in enumerate(starts)
    ]
    lower_bound, _ = catalecticant_rank_lower_bound(case.polynomial)
    stages = [
        summarize_prefix(records, cumulative_starts, lower_bound)
        for cumulative_starts in START_COUNTS
    ]
    started = time.perf_counter()
    auto_result = solve_double_vandermonde_auto_mn(
        case.polynomial,
        max_m=case.search_max_m,
        max_n=case.search_max_n,
        n_starts=START_COUNTS[-1],
        seed=case.case_seed,
        init_scale=INIT_SCALE,
        residual_tol=RESIDUAL_TOL,
        rank_lower_bound=lower_bound,
        catalecticant_guided_pruning=True,
        adaptive_multistart=False,
        optimizer_gtol=OPTIMIZER_GTOL,
    )
    auto_runtime = time.perf_counter() - started
    auto_mn_64 = AutoMN64Result(
        case_id=case.case_id,
        success=bool(auto_result.success),
        selected_m=int(auto_result.selected_m),
        selected_n=int(auto_result.selected_n),
        recovered_nnz=int(auto_result.nnz),
        moment_residual=float(auto_result.residual_norm),
        polynomial_residual=(
            float(auto_result.polynomial_residual)
            if auto_result.polynomial_residual is not None
            else None
        ),
        evaluated_grid_count=sum(
            bool(record.get("evaluated", True))
            for record in auto_result.grid_history
        ),
        rank_lower_bound=int(lower_bound),
        certified_optimal=bool(
            auto_result.success and auto_result.nnz == lower_bound
        ),
        runtime_seconds=float(auto_runtime),
    )
    return records, stages, auto_mn_64


def summarize_results(
    cases: Sequence[GeneralWaringCase],
    records: Sequence[InitializationCoverageResult],
    stages: Sequence[InitializationCoverageStage],
    auto_mn_results: Sequence[AutoMN64Result],
) -> dict[str, object]:
    """Summarize rescue stages and nearest sampled initialization by case."""
    by_case: dict[str, object] = {}
    auto_by_case = {record.case_id: record for record in auto_mn_results}
    for case in cases:
        case_records = [record for record in records if record.case_id == case.case_id]
        case_stages = [stage for stage in stages if stage.case_id == case.case_id]
        successes = [record for record in case_records if record.success]
        nearest = min(case_records, key=lambda record: record.joint_node_error)
        first_success = successes[0] if successes else None
        auto_result = auto_by_case[case.case_id]
        by_case[case.case_id] = {
            "degree": case.degree,
            "planted_term_count": case.planted_term_count,
            "difficulty_class": case.difficulty_class,
            "case_seed": case.case_seed,
            "rank_lower_bound": case_stages[0].rank_lower_bound,
            "success_by_64": bool(successes),
            "first_success_start_index": (
                first_success.start_index if first_success is not None else None
            ),
            "first_success_initial_joint_node_error": (
                first_success.joint_node_error if first_success is not None else None
            ),
            "nearest_start_index": nearest.start_index,
            "minimum_initial_joint_node_error": nearest.joint_node_error,
            "formal_auto_mn_64": asdict(auto_result),
            "stages": [asdict(stage) for stage in case_stages],
        }
    return {
        "global_seed": GLOBAL_SEED,
        "case_count": len(cases),
        "optimizer_gtol": OPTIMIZER_GTOL,
        "residual_tol": RESIDUAL_TOL,
        "init_scale": INIT_SCALE,
        "start_counts": START_COUNTS,
        "adaptive_multistart": False,
        "planted_matching_grid_only": True,
        "formal_auto_mn_64_guided_pruning": True,
        "catalecticant_lower_bound_used_for_certification": True,
        "total_unique_starts_executed": len(records),
        "by_case": by_case,
    }


def _write_start_results(
    records: Sequence[InitializationCoverageResult], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=START_RESULT_FIELDS)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row["initial_b"] = json.dumps(row["initial_b"], separators=(",", ":"))
            row["initial_c"] = json.dumps(row["initial_c"], separators=(",", ":"))
            writer.writerow(row)


def _write_stage_results(
    stages: Sequence[InitializationCoverageStage], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STAGE_RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(stage) for stage in stages)


def _write_auto_mn_results(
    records: Sequence[AutoMN64Result], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUTO_MN_RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose general-Waring automatic-initialization coverage."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=positive_worker_count, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = select_remaining_failure_cases()
    def report(completed, total, case, result):
        records, stages, auto_mn_64 = result
        final = stages[-1]
        print(f"[{completed}/{total}] {case.case_id}")
        print(
            f"  success_by_64={final.success}, "
            f"first_success={final.first_success_start_index}, "
            f"min_initial_error={final.minimum_initial_joint_node_error:.6e}, "
            f"formal_auto_mn_64_success={auto_mn_64.success}"
        )

    grouped = run_case_tasks_in_order(
        cases, run_case_coverage, workers=args.workers, progress=report
    )
    all_records = [record for records, _, _ in grouped for record in records]
    all_stages = [stage for _, stages, _ in grouped for stage in stages]
    all_auto_mn_results = [auto_result for _, _, auto_result in grouped]

    output_dir = args.output_dir.resolve()
    _write_start_results(all_records, output_dir / "starts.csv")
    _write_stage_results(all_stages, output_dir / "stages.csv")
    _write_auto_mn_results(all_auto_mn_results, output_dir / "auto_mn_64.csv")
    summary = summarize_results(
        cases, all_records, all_stages, all_auto_mn_results
    )
    summary["workers"] = args.workers
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
