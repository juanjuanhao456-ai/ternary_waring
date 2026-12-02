"""Retry only the 50 failed mixed5000-v1 G1 cases with 32 starts.

The diagnostic reads the completed full-G1 CSV, verifies that it describes the
official seed-2050 1500-case manifest, and reruns only rows whose staged final
result failed.  Solver, generator, tolerance, and benchmark schemas remain
unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ternary_waring.double_vandermonde_sparse.general_waring_large_v1_cases import (  # noqa: E402
    GeneralWaringLargeV1Case,
    generate_general_waring_large_v1_cases,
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


GLOBAL_SEED = 2050
EXPECTED_RESULT_COUNT = 1500
EXPECTED_FAILURE_COUNT = 50
PREFIX_STARTS = 16
RESCUE_STARTS = 32
INIT_SCALE = 1.0
RESIDUAL_TOL = 1e-8
OPTIMIZER_GTOL = 1e-12
DEFAULT_SOURCE_RESULTS = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde_general_waring_large_v1_seed2050"
    / "results.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_large_v1_failure_rescue32"
)


@dataclass(frozen=True)
class OriginalFailure:
    """The fields needed from one failed formal G1 result row."""

    case_id: str
    original_nnz: int
    original_moment_residual: float
    original_polynomial_residual: float | None


@dataclass(frozen=True)
class RescueResult:
    """One unchanged 32-start auto-grid retry and its original metrics."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty: str
    original_nnz: int
    original_moment_residual: float
    original_polynomial_residual: float | None
    rescued: bool
    selected_m: int | None
    selected_n: int | None
    new_nnz: int | None
    rank_lower_bound: int
    new_moment_residual: float | None
    new_polynomial_residual: float | None
    runtime_seconds: float
    failure_reason: str | None = None


RESULT_FIELDS = tuple(RescueResult.__dataclass_fields__)
_REQUIRED_SOURCE_FIELDS = {
    "case_id",
    "final_success",
    "recovered_nnz",
    "moment_residual",
    "polynomial_residual",
}


def _parse_required_bool(value: str, *, field: str, case_id: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(
        f"Invalid {field} value {value!r} for case_id {case_id!r}."
    )


def _parse_optional_float(value: str) -> float | None:
    stripped = value.strip()
    return float(stripped) if stripped else None


def read_original_failures(
    path: Path,
    *,
    expected_total: int = EXPECTED_RESULT_COUNT,
    expected_failures: int = EXPECTED_FAILURE_COUNT,
) -> tuple[list[str], list[OriginalFailure]]:
    """Read and strictly validate the completed formal G1 results CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(_REQUIRED_SOURCE_FIELDS - fieldnames)
        if missing:
            raise ValueError(
                "Formal G1 results CSV is missing fields: " + ", ".join(missing)
            )
        rows = list(reader)

    if len(rows) != expected_total:
        raise ValueError(
            f"Expected {expected_total} formal G1 rows, found {len(rows)}."
        )

    all_case_ids: list[str] = []
    failures: list[OriginalFailure] = []
    seen: set[str] = set()
    for row in rows:
        case_id = row["case_id"].strip()
        if not case_id:
            raise ValueError("Formal G1 results CSV contains an empty case_id.")
        if case_id in seen:
            raise ValueError(f"Duplicate case_id {case_id!r} in formal G1 results.")
        seen.add(case_id)
        all_case_ids.append(case_id)
        final_success = _parse_required_bool(
            row["final_success"], field="final_success", case_id=case_id
        )
        if final_success:
            continue
        failures.append(
            OriginalFailure(
                case_id=case_id,
                original_nnz=int(row["recovered_nnz"]),
                original_moment_residual=float(row["moment_residual"]),
                original_polynomial_residual=_parse_optional_float(
                    row["polynomial_residual"]
                ),
            )
        )

    if len(failures) != expected_failures:
        raise ValueError(
            f"Expected {expected_failures} failed G1 rows, found {len(failures)}."
        )
    return all_case_ids, failures


def match_failures_to_manifest(
    all_result_case_ids: Sequence[str],
    failures: Sequence[OriginalFailure],
    manifest: Sequence[GeneralWaringLargeV1Case],
) -> list[tuple[OriginalFailure, GeneralWaringLargeV1Case]]:
    """Match failures while proving the CSV is the official complete manifest."""
    manifest_by_id = {case.case_id: case for case in manifest}
    if len(manifest_by_id) != len(manifest):
        raise ValueError("Official G1 manifest contains duplicate case IDs.")
    if set(all_result_case_ids) != set(manifest_by_id):
        missing = sorted(set(manifest_by_id) - set(all_result_case_ids))
        unknown = sorted(set(all_result_case_ids) - set(manifest_by_id))
        raise ValueError(
            "Formal G1 result manifest does not match the official manifest: "
            f"missing={missing[:5]}, unknown={unknown[:5]}."
        )
    failure_by_id = {record.case_id: record for record in failures}
    if len(failure_by_id) != len(failures):
        raise ValueError("Failure rows contain duplicate case IDs.")
    unknown_failures = sorted(set(failure_by_id) - set(manifest_by_id))
    if unknown_failures:
        raise ValueError(f"Unknown failed G1 case IDs: {unknown_failures}")
    return [
        (failure_by_id[case.case_id], case)
        for case in manifest
        if case.case_id in failure_by_id
    ]


def assert_32_start_prefix_consistency(case: GeneralWaringLargeV1Case) -> None:
    """Prove the 32-start manifests extend the original 16-start manifests."""
    for m in range(1, case.search_max_m + 1):
        for n in range(1, case.search_max_n + 1):
            starts_16 = generate_initial_bc(
                m,
                n,
                n_starts=PREFIX_STARTS,
                seed=case.case_seed,
                scale=INIT_SCALE,
            )
            starts_32 = generate_initial_bc(
                m,
                n,
                n_starts=RESCUE_STARTS,
                seed=case.case_seed,
                scale=INIT_SCALE,
            )
            for index, ((b16, c16), (b32, c32)) in enumerate(
                zip(starts_16, starts_32[:PREFIX_STARTS], strict=True)
            ):
                if not (np.array_equal(b16, b32) and np.array_equal(c16, c32)):
                    raise RuntimeError(
                        "32-start initialization prefix differs from 16-start "
                        f"for {case.case_id}, grid ({m}, {n}), index {index}."
                    )


def run_rescue_case(
    original: OriginalFailure,
    case: GeneralWaringLargeV1Case,
) -> RescueResult:
    """Run one failure with the fixed 32-start rescue configuration."""
    if original.case_id != case.case_id:
        raise ValueError("Original result and generated case IDs do not match.")
    assert_32_start_prefix_consistency(case)
    rank_lower_bound, _ = catalecticant_rank_lower_bound(case.polynomial)
    started = time.perf_counter()
    try:
        result = solve_double_vandermonde_auto_mn(
            case.polynomial,
            max_m=case.search_max_m,
            max_n=case.search_max_n,
            n_starts=RESCUE_STARTS,
            seed=case.case_seed,
            init_scale=INIT_SCALE,
            residual_tol=RESIDUAL_TOL,
            rank_lower_bound=rank_lower_bound,
            catalecticant_guided_pruning=True,
            adaptive_multistart=True,
            optimizer_gtol=OPTIMIZER_GTOL,
        )
        runtime = time.perf_counter() - started
        return RescueResult(
            case_id=case.case_id,
            degree=case.degree,
            planted_term_count=case.planted_term_count,
            difficulty=case.difficulty_class,
            original_nnz=original.original_nnz,
            original_moment_residual=original.original_moment_residual,
            original_polynomial_residual=original.original_polynomial_residual,
            rescued=bool(result.success),
            selected_m=int(result.selected_m),
            selected_n=int(result.selected_n),
            new_nnz=int(result.nnz),
            rank_lower_bound=int(rank_lower_bound),
            new_moment_residual=float(result.residual_norm),
            new_polynomial_residual=(
                float(result.polynomial_residual)
                if result.polynomial_residual is not None
                else None
            ),
            runtime_seconds=float(runtime),
        )
    except Exception as error:
        return RescueResult(
            case_id=case.case_id,
            degree=case.degree,
            planted_term_count=case.planted_term_count,
            difficulty=case.difficulty_class,
            original_nnz=original.original_nnz,
            original_moment_residual=original.original_moment_residual,
            original_polynomial_residual=original.original_polynomial_residual,
            rescued=False,
            selected_m=None,
            selected_n=None,
            new_nnz=None,
            rank_lower_bound=int(rank_lower_bound),
            new_moment_residual=None,
            new_polynomial_residual=None,
            runtime_seconds=float(time.perf_counter() - started),
            failure_reason=f"{type(error).__name__}: {error}",
        )


def _group_rescues(
    records: Sequence[RescueResult], key,
) -> dict[str, dict[str, int | float]]:
    groups: dict[str, list[RescueResult]] = defaultdict(list)
    for record in records:
        groups[str(key(record))].append(record)
    return {
        name: {
            "total": len(group),
            "rescued_count": sum(record.rescued for record in group),
            "rescued_rate": sum(record.rescued for record in group) / len(group),
        }
        for name, group in sorted(groups.items())
    }


def summarize_rescues(records: Sequence[RescueResult]) -> dict[str, object]:
    """Summarize rescue counts without changing formal benchmark semantics."""
    records = list(records)
    rescued_count = sum(record.rescued for record in records)
    return {
        "global_seed": GLOBAL_SEED,
        "total_failures": len(records),
        "rescued_count": rescued_count,
        "remaining_failure_count": len(records) - rescued_count,
        "n_starts": RESCUE_STARTS,
        "optimizer_gtol": OPTIMIZER_GTOL,
        "residual_tol": RESIDUAL_TOL,
        "catalecticant_guided_pruning": True,
        "adaptive_multistart": True,
        "rescued_by_degree": _group_rescues(records, lambda item: item.degree),
        "rescued_by_r": _group_rescues(
            records, lambda item: item.planted_term_count
        ),
        "rescued_by_difficulty": _group_rescues(
            records, lambda item: item.difficulty
        ),
        "total_runtime_seconds": sum(
            record.runtime_seconds for record in records
        ),
    }


def write_results(records: Sequence[RescueResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def _positive_worker_count(value: str) -> int:
    try:
        workers = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be a positive integer") from error
    if workers < 1:
        raise argparse.ArgumentTypeError("workers must be a positive integer")
    return workers


def _print_progress(completed: int, total: int, result: RescueResult) -> None:
    print(f"[{completed}/{total}] {result.case_id}")
    print(
        f"  rescued={result.rescued}, nnz={result.new_nnz}, "
        f"moment_residual={result.new_moment_residual}, "
        f"runtime={result.runtime_seconds:.3f}s"
    )


def run_rescue_cases(
    selected: Sequence[tuple[OriginalFailure, GeneralWaringLargeV1Case]],
    *,
    workers: int = 1,
    executor_factory: Any = ProcessPoolExecutor,
    completion_iterator: Callable[[Iterable[object]], Iterable[object]] = as_completed,
) -> list[RescueResult]:
    """Run one independent case per task and restore canonical result order."""
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    selected = list(selected)
    if workers == 1:
        results = []
        for index, (original, case) in enumerate(selected, start=1):
            result = run_rescue_case(original, case)
            results.append(result)
            _print_progress(index, len(selected), result)
        return results

    results_by_id: dict[str, RescueResult] = {}
    with executor_factory(max_workers=workers) as executor:
        submitted = {
            executor.submit(run_rescue_case, original, case): case
            for original, case in selected
        }
        for completed, future in enumerate(
            completion_iterator(submitted), start=1
        ):
            case = submitted[future]
            result = future.result()
            if result.case_id != case.case_id:
                raise RuntimeError(
                    "Rescue worker returned the wrong case_id: "
                    f"expected {case.case_id!r}, got {result.case_id!r}."
                )
            if result.case_id in results_by_id:
                raise RuntimeError(
                    f"Rescue worker returned duplicate case_id {result.case_id!r}."
                )
            results_by_id[result.case_id] = result
            _print_progress(completed, len(selected), result)

    return [results_by_id[case.case_id] for _, case in selected]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retry the 50 formal mixed5000-v1 G1 failures with 32 starts."
    )
    parser.add_argument(
        "--source-results", type=Path, default=DEFAULT_SOURCE_RESULTS
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--workers",
        type=_positive_worker_count,
        default=1,
        help="Number of case-level worker processes (default: 1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    all_case_ids, failures = read_original_failures(args.source_results.resolve())
    manifest = generate_general_waring_large_v1_cases(global_seed=GLOBAL_SEED)
    selected = match_failures_to_manifest(all_case_ids, failures, manifest)
    if len(selected) != EXPECTED_FAILURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FAILURE_COUNT} matched failures, found {len(selected)}."
        )

    results = run_rescue_cases(selected, workers=args.workers)

    output_dir = args.output_dir.resolve()
    write_results(results, output_dir / "results.csv")
    summary = summarize_rescues(results)
    summary["workers"] = args.workers
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
