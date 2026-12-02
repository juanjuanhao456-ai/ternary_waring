"""Diagnose the four structured-large-v1 F1/F2 pilot failures.

The script reuses the official seed-2040 cases and compares exact-grid starts
against a relaxed 4x4 search.  It does not alter benchmark metadata or solver
configuration.  Test D is run only when both the relaxed-grid Test B and the
16-start exact-grid Test C fail.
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
    DoubleVandermondeBenchmarkCase,
    generate_double_vandermonde_structured_large_v1_cases,
)
from ternary_waring.double_vandermonde_sparse.initialization import (  # noqa: E402
    generate_initial_bc,
)
from ternary_waring.double_vandermonde_sparse.mn_search import (  # noqa: E402
    solve_double_vandermonde_auto_mn,
)
from ternary_waring.rank_diagnostics import (  # noqa: E402
    catalecticant_rank_lower_bound,
)


GLOBAL_SEED = 2040
RESIDUAL_TOL = 1e-8
INIT_SCALE = 1.0
FAILURE_CASE_IDS = (
    "dv_large_v1_F_d08_shared_b_closer_nodes_m01_n04_k04_F1_r0000",
    "dv_large_v1_F_d08_shared_c_closer_nodes_m04_n01_k04_F2_r0003",
    "dv_large_v1_F_d12_shared_b_closer_nodes_m01_n04_k04_F1_r0009",
    "dv_large_v1_F_d12_shared_c_closer_nodes_m04_n01_k04_F2_r0006",
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "structured_large_v1_f1_f2_diagnostic"
)


@dataclass(frozen=True)
class DiagnosticTestSpec:
    """Fixed configuration for one diagnostic test."""

    test_name: str
    max_m: int
    max_n: int
    n_starts: int


@dataclass
class DiagnosticResult:
    """One case/test result plus aggregated auto-grid diagnostics."""

    case_id: str
    test_name: str
    max_m: int
    max_n: int
    n_starts: int
    success: bool
    selected_m: int | None
    selected_n: int | None
    selected_grid_matches_planted: bool | None
    nnz: int | None
    rank_lower_bound: int
    moment_residual: float | None
    polynomial_residual: float | None
    runtime_seconds: float
    evaluated_grid_count: int
    capacity_skipped_grid_count: int
    certified_skipped_grid_count: int
    requested_starts_total: int
    executed_starts_total: int
    early_stopped_grid_count: int
    selected_requested_n_starts: int | None
    selected_executed_n_starts: int | None
    selected_early_stopped: bool | None
    selected_early_stop_stage: int | None
    selected_early_stop_reason: str | None
    failure_reason: str | None = None


RESULT_FIELDS = tuple(DiagnosticResult.__dataclass_fields__)


def select_failure_cases() -> list[DoubleVandermondeBenchmarkCase]:
    """Return the four official cases in the approved diagnostic order."""
    manifest = generate_double_vandermonde_structured_large_v1_cases(
        global_seed=GLOBAL_SEED
    )
    by_id = {case.case_id: case for case in manifest}
    missing = [case_id for case_id in FAILURE_CASE_IDS if case_id not in by_id]
    if missing:
        raise ValueError(f"Official manifest is missing case IDs: {missing}")
    return [by_id[case_id] for case_id in FAILURE_CASE_IDS]


def required_test_specs(
    case: DoubleVandermondeBenchmarkCase,
) -> tuple[DiagnosticTestSpec, ...]:
    """Return the mandatory A/B/C configurations for one official case."""
    if case.search_max_m is None or case.search_max_n is None:
        raise ValueError(f"Exact search bounds are missing for {case.case_id!r}")
    return (
        DiagnosticTestSpec("A_exact_8", case.search_max_m, case.search_max_n, 8),
        DiagnosticTestSpec("B_relaxed_4x4_8", 4, 4, 8),
        DiagnosticTestSpec("C_exact_16", case.search_max_m, case.search_max_n, 16),
    )


def optional_test_d_spec(
    case: DoubleVandermondeBenchmarkCase,
) -> DiagnosticTestSpec:
    """Return the optional 32-start exact-grid configuration."""
    if case.search_max_m is None or case.search_max_n is None:
        raise ValueError(f"Exact search bounds are missing for {case.case_id!r}")
    return DiagnosticTestSpec(
        "D_exact_32", case.search_max_m, case.search_max_n, 32
    )


def should_run_test_d(results: Sequence[DiagnosticResult]) -> bool:
    """Run D exactly when both B and C have failed."""
    by_name = {result.test_name: result for result in results}
    try:
        return not by_name["B_relaxed_4x4_8"].success and not by_name[
            "C_exact_16"
        ].success
    except KeyError as error:
        raise ValueError("Tests B and C must finish before deciding Test D") from error


def assert_initialization_prefix_consistency(
    case: DoubleVandermondeBenchmarkCase,
) -> None:
    """Assert that 8/16/32-start exact-grid lists share identical prefixes."""
    if case.search_max_m is None or case.search_max_n is None:
        raise ValueError(f"Exact search bounds are missing for {case.case_id!r}")
    starts_by_count = {
        count: generate_initial_bc(
            case.search_max_m,
            case.search_max_n,
            n_starts=count,
            seed=case.case_seed,
            scale=INIT_SCALE,
        )
        for count in (8, 16, 32)
    }
    for shorter, longer in ((8, 16), (16, 32)):
        for index, (b, c) in enumerate(starts_by_count[shorter]):
            longer_b, longer_c = starts_by_count[longer][index]
            np.testing.assert_array_equal(b, longer_b)
            np.testing.assert_array_equal(c, longer_c)


def _grid_history_counts(
    grid_history: Sequence[dict[str, object]],
) -> dict[str, int]:
    evaluated = [record for record in grid_history if record.get("evaluated")]
    return {
        "evaluated_grid_count": len(evaluated),
        "capacity_skipped_grid_count": sum(
            record.get("skip_reason") == "capacity_below_rank_lower_bound"
            for record in grid_history
        ),
        "certified_skipped_grid_count": sum(
            record.get("skip_reason")
            == "structurally_worse_than_certified_candidate"
            for record in grid_history
        ),
        "requested_starts_total": sum(
            int(record.get("requested_n_starts", 0) or 0)
            for record in evaluated
        ),
        "executed_starts_total": sum(
            int(record.get("executed_n_starts", 0) or 0)
            for record in evaluated
        ),
        "early_stopped_grid_count": sum(
            bool(record.get("early_stopped", False)) for record in evaluated
        ),
    }


def run_diagnostic_test(
    case: DoubleVandermondeBenchmarkCase,
    spec: DiagnosticTestSpec,
    rank_lower_bound: int,
) -> DiagnosticResult:
    """Run one unchanged auto-grid solve and collect its raw history."""
    started = time.perf_counter()
    try:
        result = solve_double_vandermonde_auto_mn(
            case.polynomial,
            max_m=spec.max_m,
            max_n=spec.max_n,
            n_starts=spec.n_starts,
            seed=case.case_seed,
            init_scale=INIT_SCALE,
            residual_tol=RESIDUAL_TOL,
            rank_lower_bound=rank_lower_bound,
            catalecticant_guided_pruning=True,
            adaptive_multistart=True,
        )
    except Exception as error:
        return DiagnosticResult(
            case_id=case.case_id,
            test_name=spec.test_name,
            max_m=spec.max_m,
            max_n=spec.max_n,
            n_starts=spec.n_starts,
            success=False,
            selected_m=None,
            selected_n=None,
            selected_grid_matches_planted=None,
            nnz=None,
            rank_lower_bound=rank_lower_bound,
            moment_residual=None,
            polynomial_residual=None,
            runtime_seconds=time.perf_counter() - started,
            evaluated_grid_count=0,
            capacity_skipped_grid_count=0,
            certified_skipped_grid_count=0,
            requested_starts_total=0,
            executed_starts_total=0,
            early_stopped_grid_count=0,
            selected_requested_n_starts=None,
            selected_executed_n_starts=None,
            selected_early_stopped=None,
            selected_early_stop_stage=None,
            selected_early_stop_reason=None,
            failure_reason=f"{type(error).__name__}: {error}",
        )

    counts = _grid_history_counts(result.grid_history)
    return DiagnosticResult(
        case_id=case.case_id,
        test_name=spec.test_name,
        max_m=spec.max_m,
        max_n=spec.max_n,
        n_starts=spec.n_starts,
        success=bool(result.success),
        selected_m=result.selected_m,
        selected_n=result.selected_n,
        selected_grid_matches_planted=(
            (result.selected_m, result.selected_n) == (case.true_m, case.true_n)
            if result.success
            else None
        ),
        nnz=result.nnz,
        rank_lower_bound=rank_lower_bound,
        moment_residual=result.residual_norm,
        polynomial_residual=result.polynomial_residual,
        runtime_seconds=time.perf_counter() - started,
        selected_requested_n_starts=result.requested_n_starts,
        selected_executed_n_starts=result.executed_n_starts,
        selected_early_stopped=result.early_stopped,
        selected_early_stop_stage=result.early_stop_stage,
        selected_early_stop_reason=result.early_stop_reason,
        failure_reason=None if result.success else result.message,
        **counts,
    )


def run_case_diagnostic(
    case: DoubleVandermondeBenchmarkCase,
) -> list[DiagnosticResult]:
    """Run A/B/C and conditionally D for one unchanged official case."""
    assert_initialization_prefix_consistency(case)
    rank_lower_bound, _ = catalecticant_rank_lower_bound(case.polynomial)
    results = [
        run_diagnostic_test(case, spec, rank_lower_bound)
        for spec in required_test_specs(case)
    ]
    if should_run_test_d(results):
        results.append(
            run_diagnostic_test(
                case, optional_test_d_spec(case), rank_lower_bound
            )
        )
    return results


def classify_case_results(results: Sequence[DiagnosticResult]) -> str:
    """Classify whether relaxed grids and/or additional starts rescue a case."""
    by_name = {result.test_name: result for result in results}
    relaxed_rescued = bool(by_name["B_relaxed_4x4_8"].success)
    more_starts_rescued = bool(by_name["C_exact_16"].success) or bool(
        by_name.get("D_exact_32") and by_name["D_exact_32"].success
    )
    if relaxed_rescued and more_starts_rescued:
        return "both_rescued"
    if relaxed_rescued:
        return "relaxed_grid_rescued"
    if more_starts_rescued:
        return "more_starts_rescued"
    return "neither_rescued"


def summarize_results(
    cases: Sequence[DoubleVandermondeBenchmarkCase],
    results: Sequence[DiagnosticResult],
) -> dict[str, object]:
    """Build a compact per-case rescue summary."""
    by_case = {
        case.case_id: [
            result for result in results if result.case_id == case.case_id
        ]
        for case in cases
    }
    classifications = {
        case_id: classify_case_results(case_results)
        for case_id, case_results in by_case.items()
    }
    runtimes = [result.runtime_seconds for result in results]
    return {
        "global_seed": GLOBAL_SEED,
        "case_count": len(cases),
        "test_result_count": len(results),
        "residual_tol": RESIDUAL_TOL,
        "init_scale": INIT_SCALE,
        "catalecticant_guided_pruning": True,
        "adaptive_multistart": True,
        "total_runtime_seconds": float(sum(runtimes)),
        "median_runtime_seconds": float(statistics.median(runtimes)),
        "classifications": classifications,
        "classification_counts": {
            label: sum(value == label for value in classifications.values())
            for label in (
                "relaxed_grid_rescued",
                "more_starts_rescued",
                "both_rescued",
                "neither_rescued",
            )
        },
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
        description="Diagnose four structured-large-v1 F1/F2 pilot failures."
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
    results = [result for case_results in grouped_results for result in case_results]

    output_dir = args.output_dir.resolve()
    _write_results_csv(results, output_dir / "results.csv")
    summary = summarize_results(cases, results)
    summary["workers"] = args.workers
    _write_summary(summary, output_dir / "summary.json")
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
