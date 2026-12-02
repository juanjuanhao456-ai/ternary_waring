"""Validate real adaptive multi-start against saved full-eight references.

The reference is the output of
``profile_double_vandermonde_adaptive_multistart.py``.  Its full-eight solve
is not repeated here: this tool runs only the opt-in adaptive solver with
Catalecticant-guided grid pruning, then compares the real result case by case
with the saved exhaustive result.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from _double_vandermonde_case_parallel import (  # noqa: E402
    positive_worker_count,
    run_case_tasks_in_order,
)

import ternary_waring.double_vandermonde_sparse.benchmark as benchmark_module  # noqa: E402
from ternary_waring.double_vandermonde_sparse.benchmark import (  # noqa: E402
    DoubleVandermondeBenchmarkCase,
    generate_double_vandermonde_comparison_cases,
)
from ternary_waring.double_vandermonde_sparse.mn_search import (  # noqa: E402
    solve_double_vandermonde_auto_mn,
)


DEFAULT_GLOBAL_SEED = 2033
DEFAULT_MAX_M = 3
DEFAULT_MAX_N = 3
DEFAULT_N_STARTS = 8
DEFAULT_RESIDUAL_TOL = 1e-8
DEFAULT_REFERENCE_SUMMARY = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "adaptive_multistart_diagnostic"
    / "summary.json"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "adaptive_multistart_real_validation"
)


@dataclass(frozen=True)
class FullEightReference:
    """Saved full-eight auto-grid outcome for one diagnostic case."""

    case_id: str
    success: bool
    selected_m: int
    selected_n: int
    recovered_nnz: int
    certified_optimal: bool
    moment_residual: float
    polynomial_residual: float


@dataclass(frozen=True)
class AdaptiveValidationResult:
    """One real adaptive result and its comparison with the full8 reference."""

    case_id: str
    structure_class: str
    degree: int
    true_m: int
    true_n: int
    true_nnz: int
    case_seed: int
    rank_lower_bound: int | None
    reference_success: bool
    reference_selected_m: int
    reference_selected_n: int
    reference_recovered_nnz: int
    reference_certified_optimal: bool
    reference_moment_residual: float
    reference_polynomial_residual: float
    adaptive_success: bool
    adaptive_selected_m: int | None
    adaptive_selected_n: int | None
    adaptive_recovered_nnz: int | None
    adaptive_certified_optimal: bool
    adaptive_moment_residual: float | None
    adaptive_polynomial_residual: float | None
    adaptive_runtime_seconds: float
    adaptive_requested_starts_total: int
    adaptive_executed_starts_total: int
    adaptive_saved_starts_total: int
    adaptive_early_stopped_grid_count: int
    selected_grid_requested_n_starts: int | None
    selected_grid_executed_n_starts: int | None
    selected_grid_early_stopped: bool | None
    selected_grid_early_stop_stage: int | None
    selected_grid_early_stop_reason: str | None
    success_matches: bool
    selected_grid_matches: bool
    nnz_matches: bool
    certified_status_matches: bool
    moment_residual_difference: float | None
    polynomial_residual_difference: float | None
    failure_reason: str | None


def _parse_bool(value: object, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{field_name} must be true or false")


def _required_int(value: object, *, field_name: str) -> int:
    if value is None or str(value).strip() == "":
        raise ValueError(f"missing required reference field {field_name}")
    return int(value)


def _required_float(value: object, *, field_name: str) -> float:
    if value is None or str(value).strip() == "":
        raise ValueError(f"missing required reference field {field_name}")
    return float(value)


def load_full8_references(
    summary_path: Path,
) -> tuple[dict[str, FullEightReference], dict[str, object]]:
    """Load full8 case outcomes from a diagnostic summary and details CSV."""
    summary_path = Path(summary_path)
    details_path = summary_path.with_name("details.csv")
    if not summary_path.is_file():
        raise FileNotFoundError(f"reference summary not found: {summary_path}")
    if not details_path.is_file():
        raise FileNotFoundError(f"reference details not found: {details_path}")

    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    try:
        config = dict(summary["config"])
        case_summaries = list(summary["auto_mn"]["cases"])
    except (KeyError, TypeError) as error:
        raise ValueError("invalid adaptive diagnostic summary schema") from error

    detail_rows: dict[tuple[str, int, int], dict[str, str]] = {}
    with details_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["case_id"],
                _required_int(row["m"], field_name="m"),
                _required_int(row["n"], field_name="n"),
            )
            if key in detail_rows:
                raise ValueError(f"duplicate reference detail row: {key}")
            detail_rows[key] = row

    references: dict[str, FullEightReference] = {}
    for item in case_summaries:
        case_id = str(item["case_id"])
        if case_id in references:
            raise ValueError(f"duplicate reference case_id: {case_id}")
        selected_m = _required_int(
            item["benchmark_selected_m"], field_name="benchmark_selected_m"
        )
        selected_n = _required_int(
            item["benchmark_selected_n"], field_name="benchmark_selected_n"
        )
        detail_key = (case_id, selected_m, selected_n)
        if detail_key not in detail_rows:
            raise ValueError(
                "reference details do not contain the selected full8 grid "
                f"for {case_id}: ({selected_m}, {selected_n})"
            )
        detail = detail_rows[detail_key]
        references[case_id] = FullEightReference(
            case_id=case_id,
            success=_parse_bool(
                item["benchmark_success"], field_name="benchmark_success"
            ),
            selected_m=selected_m,
            selected_n=selected_n,
            recovered_nnz=_required_int(
                item["benchmark_recovered_nnz"],
                field_name="benchmark_recovered_nnz",
            ),
            certified_optimal=_parse_bool(
                item["full_auto_mn_certified"],
                field_name="full_auto_mn_certified",
            ),
            moment_residual=_required_float(
                detail["full_residual_norm"],
                field_name="full_residual_norm",
            ),
            polynomial_residual=_required_float(
                detail["full_polynomial_residual"],
                field_name="full_polynomial_residual",
            ),
        )
    return references, config


def _validate_reference_config(
    config: dict[str, object],
    *,
    global_seed: int,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
    reference_case_ids: Sequence[str],
    manifest_case_ids: Sequence[str],
) -> None:
    expected = {
        "global_seed": global_seed,
        "max_m": max_m,
        "max_n": max_n,
        "n_starts": n_starts,
        "catalecticant_guided_pruning": True,
    }
    mismatches = [key for key, value in expected.items() if config.get(key) != value]
    if "dataset" in config:
        if config["dataset"] != "ablation":
            mismatches.append("dataset")
    else:
        reference_ids = set(reference_case_ids)
        manifest_ids = set(manifest_case_ids)
        if config.get("case_count") != 60:
            mismatches.append("legacy case_count")
        if len(manifest_case_ids) != 60:
            mismatches.append("legacy manifest case_count")
        if reference_ids != manifest_ids or len(reference_case_ids) != 60:
            mismatches.append("legacy case_id manifest")
    stored_tol = float(config.get("residual_tol", float("nan")))
    if stored_tol != residual_tol:
        mismatches.append("residual_tol")
    if mismatches:
        raise ValueError(
            "reference diagnostic configuration mismatch for "
            + ", ".join(mismatches)
        )


def match_manifest_references(
    cases: Sequence[DoubleVandermondeBenchmarkCase],
    references: dict[str, FullEightReference],
) -> list[FullEightReference]:
    """Return references in manifest order, rejecting missing case IDs."""
    missing = [case.case_id for case in cases if case.case_id not in references]
    if missing:
        raise ValueError(
            "full8 reference is missing manifest case_id(s): " + ", ".join(missing)
        )
    return [references[case.case_id] for case in cases]


def _evaluated_grid_records(grid_history: object) -> list[dict[str, object]]:
    return [
        dict(record)
        for record in grid_history
        if bool(record.get("evaluated", True))
    ]


def benchmark_real_adaptive_case(
    case: DoubleVandermondeBenchmarkCase,
    reference: FullEightReference,
    *,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
) -> AdaptiveValidationResult:
    """Run only real adaptive+guided auto-mn and compare it with full8."""
    rank_lower_bound = benchmark_module._safe_catalecticant_rank_lower_bound(
        case.polynomial
    )
    started = time.perf_counter()
    try:
        result = solve_double_vandermonde_auto_mn(
            case.polynomial,
            max_m=max_m,
            max_n=max_n,
            n_starts=n_starts,
            seed=case.case_seed,
            residual_tol=residual_tol,
            rank_lower_bound=rank_lower_bound,
            catalecticant_guided_pruning=True,
            adaptive_multistart=True,
        )
    except Exception as error:
        runtime = time.perf_counter() - started
        return AdaptiveValidationResult(
            case_id=case.case_id,
            structure_class=case.structure_class,
            degree=case.degree,
            true_m=case.true_m,
            true_n=case.true_n,
            true_nnz=case.true_nnz,
            case_seed=case.case_seed,
            rank_lower_bound=rank_lower_bound,
            reference_success=reference.success,
            reference_selected_m=reference.selected_m,
            reference_selected_n=reference.selected_n,
            reference_recovered_nnz=reference.recovered_nnz,
            reference_certified_optimal=reference.certified_optimal,
            reference_moment_residual=reference.moment_residual,
            reference_polynomial_residual=reference.polynomial_residual,
            adaptive_success=False,
            adaptive_selected_m=None,
            adaptive_selected_n=None,
            adaptive_recovered_nnz=None,
            adaptive_certified_optimal=False,
            adaptive_moment_residual=None,
            adaptive_polynomial_residual=None,
            adaptive_runtime_seconds=runtime,
            adaptive_requested_starts_total=0,
            adaptive_executed_starts_total=0,
            adaptive_saved_starts_total=0,
            adaptive_early_stopped_grid_count=0,
            selected_grid_requested_n_starts=None,
            selected_grid_executed_n_starts=None,
            selected_grid_early_stopped=None,
            selected_grid_early_stop_stage=None,
            selected_grid_early_stop_reason=None,
            success_matches=not reference.success,
            selected_grid_matches=False,
            nnz_matches=False,
            certified_status_matches=not reference.certified_optimal,
            moment_residual_difference=None,
            polynomial_residual_difference=None,
            failure_reason=f"{type(error).__name__}: {error}",
        )

    runtime = time.perf_counter() - started
    evaluated = _evaluated_grid_records(result.grid_history)
    requested_total = sum(
        int(record.get("requested_n_starts", n_starts)) for record in evaluated
    )
    executed_total = sum(
        int(record.get("executed_n_starts", n_starts)) for record in evaluated
    )
    adaptive_success = bool(result.success)
    adaptive_nnz = int(result.nnz)
    adaptive_certified = bool(
        adaptive_success
        and rank_lower_bound is not None
        and adaptive_nnz == rank_lower_bound
    )
    adaptive_moment_residual = float(result.residual_norm)
    adaptive_polynomial_residual = (
        float(result.polynomial_residual)
        if result.polynomial_residual is not None
        else None
    )
    selected_record = next(
        (record for record in evaluated if bool(record.get("selected", False))),
        None,
    )

    return AdaptiveValidationResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        case_seed=case.case_seed,
        rank_lower_bound=rank_lower_bound,
        reference_success=reference.success,
        reference_selected_m=reference.selected_m,
        reference_selected_n=reference.selected_n,
        reference_recovered_nnz=reference.recovered_nnz,
        reference_certified_optimal=reference.certified_optimal,
        reference_moment_residual=reference.moment_residual,
        reference_polynomial_residual=reference.polynomial_residual,
        adaptive_success=adaptive_success,
        adaptive_selected_m=int(result.selected_m),
        adaptive_selected_n=int(result.selected_n),
        adaptive_recovered_nnz=adaptive_nnz,
        adaptive_certified_optimal=adaptive_certified,
        adaptive_moment_residual=adaptive_moment_residual,
        adaptive_polynomial_residual=adaptive_polynomial_residual,
        adaptive_runtime_seconds=runtime,
        adaptive_requested_starts_total=requested_total,
        adaptive_executed_starts_total=executed_total,
        adaptive_saved_starts_total=requested_total - executed_total,
        adaptive_early_stopped_grid_count=sum(
            bool(record.get("early_stopped", False)) for record in evaluated
        ),
        selected_grid_requested_n_starts=(
            int(selected_record["requested_n_starts"])
            if selected_record is not None
            else None
        ),
        selected_grid_executed_n_starts=(
            int(selected_record["executed_n_starts"])
            if selected_record is not None
            else None
        ),
        selected_grid_early_stopped=(
            bool(selected_record.get("early_stopped", False))
            if selected_record is not None
            else None
        ),
        selected_grid_early_stop_stage=(
            int(selected_record["early_stop_stage"])
            if selected_record is not None
            and selected_record.get("early_stop_stage") is not None
            else None
        ),
        selected_grid_early_stop_reason=(
            str(selected_record["early_stop_reason"])
            if selected_record is not None
            and selected_record.get("early_stop_reason") is not None
            else None
        ),
        success_matches=adaptive_success == reference.success,
        selected_grid_matches=(
            int(result.selected_m) == reference.selected_m
            and int(result.selected_n) == reference.selected_n
        ),
        nnz_matches=adaptive_nnz == reference.recovered_nnz,
        certified_status_matches=(
            adaptive_certified == reference.certified_optimal
        ),
        moment_residual_difference=(
            adaptive_moment_residual - reference.moment_residual
        ),
        polynomial_residual_difference=(
            adaptive_polynomial_residual - reference.polynomial_residual
            if adaptive_polynomial_residual is not None
            else None
        ),
        failure_reason=None if adaptive_success else str(result.message),
    )


def _run_validation_task(task):
    """Execute one case/reference pair as one process-pool task."""
    case, reference, max_m, max_n, n_starts, residual_tol = task
    return benchmark_real_adaptive_case(
        case,
        reference,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        residual_tol=residual_tol,
    )


def _residual_difference_summary(values: Sequence[float | None]) -> dict[str, object]:
    finite = [float(value) for value in values if value is not None]
    absolute = [abs(value) for value in finite]
    return {
        "evaluable_count": len(finite),
        "median_difference": statistics.median(finite) if finite else None,
        "median_absolute_difference": (
            statistics.median(absolute) if absolute else None
        ),
        "max_absolute_difference": max(absolute) if absolute else None,
    }


def summarize_adaptive_validation(
    results: Sequence[AdaptiveValidationResult],
) -> dict[str, object]:
    """Summarize correctness matches and real adaptive runtime."""
    runtimes = [result.adaptive_runtime_seconds for result in results]
    return {
        "case_count": len(results),
        "success_match_count": sum(result.success_matches for result in results),
        "selected_grid_match_count": sum(
            result.selected_grid_matches for result in results
        ),
        "nnz_match_count": sum(result.nnz_matches for result in results),
        "certified_status_match_count": sum(
            result.certified_status_matches for result in results
        ),
        "adaptive_success_count": sum(result.adaptive_success for result in results),
        "total_adaptive_runtime_seconds": sum(runtimes),
        "median_adaptive_runtime_seconds": (
            statistics.median(runtimes) if runtimes else None
        ),
        "max_adaptive_runtime_seconds": max(runtimes) if runtimes else None,
        "adaptive_requested_starts_total": sum(
            result.adaptive_requested_starts_total for result in results
        ),
        "adaptive_executed_starts_total": sum(
            result.adaptive_executed_starts_total for result in results
        ),
        "adaptive_saved_starts_total": sum(
            result.adaptive_saved_starts_total for result in results
        ),
        "moment_residual_differences": _residual_difference_summary(
            [result.moment_residual_difference for result in results]
        ),
        "polynomial_residual_differences": _residual_difference_summary(
            [result.polynomial_residual_difference for result in results]
        ),
    }


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    return value


def _write_results_csv(
    results: Sequence[AdaptiveValidationResult], path: Path
) -> None:
    columns = [field.name for field in fields(AdaptiveValidationResult)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {key: _csv_value(value) for key, value in asdict(result).items()}
            )


def _write_json(payload: object, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run real adaptive multi-start and compare it with saved full8 "
            "diagnostic references."
        )
    )
    parser.add_argument("--global-seed", type=int, default=DEFAULT_GLOBAL_SEED)
    parser.add_argument("--max-m", type=_positive_integer, default=DEFAULT_MAX_M)
    parser.add_argument("--max-n", type=_positive_integer, default=DEFAULT_MAX_N)
    parser.add_argument(
        "--n-starts", type=_positive_integer, default=DEFAULT_N_STARTS
    )
    parser.add_argument("--residual-tol", type=float, default=DEFAULT_RESIDUAL_TOL)
    parser.add_argument(
        "--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=_positive_integer)
    parser.add_argument("--workers", type=positive_worker_count, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    full_manifest = generate_double_vandermonde_comparison_cases(
        global_seed=args.global_seed
    )
    references, reference_config = load_full8_references(args.reference_summary)
    _validate_reference_config(
        reference_config,
        global_seed=args.global_seed,
        max_m=args.max_m,
        max_n=args.max_n,
        n_starts=args.n_starts,
        residual_tol=args.residual_tol,
        reference_case_ids=tuple(references),
        manifest_case_ids=tuple(case.case_id for case in full_manifest),
    )
    cases = (
        full_manifest[: args.limit]
        if args.limit is not None
        else full_manifest
    )
    ordered_references = match_manifest_references(cases, references)

    tasks = [
        (
            case,
            reference,
            args.max_m,
            args.max_n,
            args.n_starts,
            args.residual_tol,
        )
        for case, reference in zip(cases, ordered_references, strict=True)
    ]

    def report(completed, total, task, result):
        case = task[0]
        print(f"[{completed}/{total}] {case.case_id}")
        print(
            f"  success={result.adaptive_success}, "
            f"grid=({result.adaptive_selected_m}, {result.adaptive_selected_n}), "
            f"nnz={result.adaptive_recovered_nnz}, "
            f"runtime={result.adaptive_runtime_seconds:.3f}s"
        )

    results = run_case_tasks_in_order(
        tasks,
        _run_validation_task,
        workers=args.workers,
        progress=report,
    )

    summary = summarize_adaptive_validation(results)
    summary["workers"] = args.workers
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.csv"
    summary_path = args.output_dir / "summary.json"
    _write_results_csv(results, results_path)
    _write_json(summary, summary_path)

    print("Real adaptive multi-start validation summary")
    print(
        f"  cases={summary['case_count']}, "
        f"success matches={summary['success_match_count']}, "
        f"grid matches={summary['selected_grid_match_count']}, "
        f"nnz matches={summary['nnz_match_count']}"
    )
    print(f"  CSV:  {results_path}")
    print(f"  JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
