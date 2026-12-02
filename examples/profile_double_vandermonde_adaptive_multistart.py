"""Diagnose adaptive multi-start opportunities without changing the solver.

The current fixed-grid auto-initialization path always executes all requested
starts.  This script temporarily wraps the module-local auto-init binding used
by ``solve_double_vandermonde_auto_mn``, lets every real solve finish normally,
and only then simulates cumulative ``1 -> 2 -> 4 -> 8`` stopping decisions from
the returned history.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import ternary_waring.double_vandermonde_sparse.mn_search as mn_search  # noqa: E402
from ternary_waring.double_vandermonde_sparse.benchmark import (  # noqa: E402
    DoubleVandermondeBenchmarkCase,
    benchmark_double_vandermonde_case,
    generate_double_vandermonde_comparison_cases,
    generate_double_vandermonde_stability_cases,
)


DEFAULT_DATASET = "ablation"
DEFAULT_GLOBAL_SEEDS = {
    "ablation": 2033,
    "stability": 2030,
}
DIFFICULTY_CLASSES = ("normal", "closer_nodes", "weight_imbalance")
DEFAULT_N_STARTS = 8
DEFAULT_MAX_M = 3
DEFAULT_MAX_N = 3
DEFAULT_RESIDUAL_TOL = 1e-8
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "adaptive_multistart_diagnostic"
)

_DETAIL_FIELDS = (
    "case_id",
    "structure_class",
    "difficulty_class",
    "degree",
    "global_seed",
    "case_seed",
    "rank_lower_bound",
    "m",
    "n",
    "requested_n_starts",
    "stage_schedule",
    "captured_history_count",
    "earliest_certified_stage",
    "exhaustive_starts",
    "adaptive_simulated_starts",
    "saved_starts",
    "start_reduction_fraction",
    "full_success",
    "adaptive_success",
    "success_matches",
    "full_nnz",
    "adaptive_nnz",
    "nnz_matches",
    "full_residual_norm",
    "adaptive_residual_norm",
    "residual_difference",
    "full_polynomial_residual",
    "adaptive_polynomial_residual",
    "polynomial_residual_difference",
    "full_support",
    "adaptive_support",
    "support_matches",
    "full_best_initialization_index",
    "adaptive_best_initialization_index",
    "best_initialization_index_matches",
    "full_history_selection_matches_solver",
    "full_auto_mn_selected_m",
    "full_auto_mn_selected_n",
    "adaptive_auto_mn_selected_m",
    "adaptive_auto_mn_selected_n",
    "auto_mn_selected_grid_matches",
    "full_auto_mn_nnz",
    "adaptive_auto_mn_nnz",
    "auto_mn_nnz_matches",
    "full_auto_mn_certified",
    "adaptive_auto_mn_certified",
    "auto_mn_certified_matches",
    "full_auto_mn_simulation_matches_solver",
    "capture_exception",
)


@dataclass
class _CapturedFixedGridCall:
    """One completed fixed-grid auto-init call observed at runtime."""

    case_id: str
    m: int
    n: int
    requested_n_starts: int
    history: list[dict[str, object]]
    solver_success: bool | None
    solver_nnz: int | None
    solver_residual_norm: float | None
    solver_polynomial_residual: float | None
    solver_support: tuple[tuple[int, int], ...] | None
    solver_best_initialization_index: int | None
    exception: str | None = None


def adaptive_stage_checkpoints(n_starts: int) -> tuple[int, ...]:
    """Return cumulative doubling checkpoints ending at ``n_starts``."""
    if isinstance(n_starts, bool) or not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    checkpoints: list[int] = []
    checkpoint = 1
    while checkpoint < n_starts:
        checkpoints.append(checkpoint)
        checkpoint *= 2
    checkpoints.append(n_starts)
    return tuple(checkpoints)


def adaptive_stage_new_indices(n_starts: int) -> tuple[tuple[int, ...], ...]:
    """Return the disjoint start indices added by each adaptive stage."""
    stages: list[tuple[int, ...]] = []
    previous = 0
    for checkpoint in adaptive_stage_checkpoints(n_starts):
        stages.append(tuple(range(previous, checkpoint)))
        previous = checkpoint
    return tuple(stages)


def _normalized_support(value: object) -> tuple[tuple[int, int], ...]:
    if value is None:
        return ()
    return tuple((int(p), int(q)) for p, q in value)


def select_history_prefix(
    history: Sequence[dict[str, object]],
    prefix_size: int,
) -> dict[str, object]:
    """Apply the current auto-init candidate rule to one history prefix."""
    if isinstance(prefix_size, bool) or not isinstance(prefix_size, int):
        raise TypeError("prefix_size must be an integer")
    if prefix_size < 1 or prefix_size > len(history):
        raise ValueError("prefix_size must select a nonempty history prefix")

    prefix = list(history[:prefix_size])
    successful = [entry for entry in prefix if bool(entry["success"])]
    if successful:
        return min(
            successful,
            key=lambda entry: (
                int(entry["nnz"]),
                float(entry["residual_norm"]),
            ),
        )
    return min(prefix, key=lambda entry: float(entry["residual_norm"]))


def _is_certified(
    selected: dict[str, object], rank_lower_bound: int | None
) -> bool:
    return bool(
        rank_lower_bound is not None
        and bool(selected["success"])
        and int(selected["nnz"]) == rank_lower_bound
    )


def _prefix_has_certified_candidate(
    history: Sequence[dict[str, object]],
    prefix_size: int,
    rank_lower_bound: int | None,
) -> bool:
    """Return whether any candidate in a prefix certifies the lower bound."""
    return any(
        _is_certified(entry, rank_lower_bound)
        for entry in history[:prefix_size]
    )


def _difference(left: object, right: object) -> float | None:
    if left is None or right is None:
        return None
    return float(left) - float(right)


def _json_support(value: object) -> str:
    return json.dumps(
        [list(index) for index in _normalized_support(value)],
        separators=(",", ":"),
    )


def simulate_fixed_grid_adaptive(
    capture: _CapturedFixedGridCall,
    *,
    rank_lower_bound: int | None,
    case: DoubleVandermondeBenchmarkCase,
) -> dict[str, object]:
    """Simulate adaptive stopping from one fully evaluated auto-init call."""
    history = capture.history
    if not history:
        return {
            "case_id": case.case_id,
            "structure_class": case.structure_class,
            "difficulty_class": case.difficulty_class,
            "degree": case.degree,
            "global_seed": case.global_seed,
            "case_seed": case.case_seed,
            "rank_lower_bound": rank_lower_bound,
            "m": capture.m,
            "n": capture.n,
            "requested_n_starts": capture.requested_n_starts,
            "stage_schedule": json.dumps(
                adaptive_stage_checkpoints(capture.requested_n_starts)
            ),
            "captured_history_count": 0,
            "earliest_certified_stage": "never",
            "exhaustive_starts": 0,
            "adaptive_simulated_starts": 0,
            "saved_starts": 0,
            "start_reduction_fraction": 0.0,
            "capture_exception": capture.exception,
        }

    requested = capture.requested_n_starts
    if len(history) != requested:
        raise RuntimeError(
            f"Grid ({capture.m},{capture.n}) returned {len(history)} history "
            f"entries for n_starts={requested}."
        )
    initialization_indices = [
        int(entry["initialization_index"]) for entry in history
    ]
    if initialization_indices != list(range(requested)):
        raise RuntimeError(
            f"Grid ({capture.m},{capture.n}) history does not contain each "
            "initialization index exactly once in canonical order."
        )

    checkpoints = adaptive_stage_checkpoints(requested)
    earliest_stage: int | None = None
    for checkpoint in checkpoints:
        if _prefix_has_certified_candidate(
            history, checkpoint, rank_lower_bound
        ):
            earliest_stage = checkpoint
            break

    adaptive_starts = earliest_stage if earliest_stage is not None else requested
    adaptive = select_history_prefix(history, adaptive_starts)
    full = select_history_prefix(history, requested)
    full_support = _normalized_support(full.get("support"))
    adaptive_support = _normalized_support(adaptive.get("support"))
    full_index = int(full["initialization_index"])
    adaptive_index = int(adaptive["initialization_index"])
    saved_starts = requested - adaptive_starts

    return {
        "case_id": case.case_id,
        "structure_class": case.structure_class,
        "difficulty_class": case.difficulty_class,
        "degree": case.degree,
        "global_seed": case.global_seed,
        "case_seed": case.case_seed,
        "rank_lower_bound": rank_lower_bound,
        "m": capture.m,
        "n": capture.n,
        "requested_n_starts": requested,
        "stage_schedule": json.dumps(checkpoints, separators=(",", ":")),
        "captured_history_count": len(history),
        "earliest_certified_stage": (
            earliest_stage if earliest_stage is not None else "never"
        ),
        "exhaustive_starts": requested,
        "adaptive_simulated_starts": adaptive_starts,
        "saved_starts": saved_starts,
        "start_reduction_fraction": saved_starts / requested,
        "full_success": bool(full["success"]),
        "adaptive_success": bool(adaptive["success"]),
        "success_matches": bool(full["success"]) == bool(adaptive["success"]),
        "full_nnz": int(full["nnz"]),
        "adaptive_nnz": int(adaptive["nnz"]),
        "nnz_matches": int(full["nnz"]) == int(adaptive["nnz"]),
        "full_residual_norm": float(full["residual_norm"]),
        "adaptive_residual_norm": float(adaptive["residual_norm"]),
        "residual_difference": _difference(
            adaptive["residual_norm"], full["residual_norm"]
        ),
        "full_polynomial_residual": full.get("polynomial_residual"),
        "adaptive_polynomial_residual": adaptive.get("polynomial_residual"),
        "polynomial_residual_difference": _difference(
            adaptive.get("polynomial_residual"),
            full.get("polynomial_residual"),
        ),
        "full_support": _json_support(full_support),
        "adaptive_support": _json_support(adaptive_support),
        "support_matches": full_support == adaptive_support,
        "full_best_initialization_index": full_index,
        "adaptive_best_initialization_index": adaptive_index,
        "best_initialization_index_matches": full_index == adaptive_index,
        "full_history_selection_matches_solver": bool(
            capture.solver_best_initialization_index == full_index
            and capture.solver_success == bool(full["success"])
            and capture.solver_nnz == int(full["nnz"])
            and capture.solver_residual_norm == float(full["residual_norm"])
            and capture.solver_polynomial_residual
            == full.get("polynomial_residual")
            and capture.solver_support == full_support
        ),
        "capture_exception": capture.exception,
    }


def select_auto_mn_candidate(
    rows: Sequence[dict[str, object]], *, adaptive: bool
) -> dict[str, object]:
    """Apply the current auto-mn selection key to simulated grid rows."""
    prefix = "adaptive" if adaptive else "full"
    candidates = [row for row in rows if row.get(f"{prefix}_success") is not None]
    if not candidates:
        raise ValueError("at least one simulated grid candidate is required")
    successful = [row for row in candidates if bool(row[f"{prefix}_success"])]
    if successful:
        return min(
            successful,
            key=lambda row: (
                int(row[f"{prefix}_nnz"]),
                int(row["m"]) * int(row["n"]),
                int(row["m"]) + int(row["n"]),
                float(row[f"{prefix}_residual_norm"]),
            ),
        )
    return min(
        candidates,
        key=lambda row: float(row[f"{prefix}_residual_norm"]),
    )


class _AutoInitHistoryCapture:
    """Temporarily capture completed auto-init calls without altering them."""

    def __init__(self) -> None:
        self.calls: list[_CapturedFixedGridCall] = []
        self.case_id = ""
        self._original = mn_search.solve_double_vandermonde_polynomial_auto_init
        self._signature = inspect.signature(self._original)

    def set_case(self, case_id: str) -> None:
        self.case_id = case_id

    def clear_case(self) -> None:
        self.case_id = ""

    def _wrapped(self, *args, **kwargs):
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        m = int(bound.arguments["m"])
        n = int(bound.arguments["n"])
        n_starts = int(bound.arguments["n_starts"])
        try:
            result = self._original(*args, **kwargs)
        except Exception as error:
            self.calls.append(
                _CapturedFixedGridCall(
                    case_id=self.case_id,
                    m=m,
                    n=n,
                    requested_n_starts=n_starts,
                    history=[],
                    solver_success=None,
                    solver_nnz=None,
                    solver_residual_norm=None,
                    solver_polynomial_residual=None,
                    solver_support=None,
                    solver_best_initialization_index=None,
                    exception=f"{type(error).__name__}: {error}",
                )
            )
            raise

        self.calls.append(
            _CapturedFixedGridCall(
                case_id=self.case_id,
                m=m,
                n=n,
                requested_n_starts=n_starts,
                history=[dict(entry) for entry in result.history],
                solver_success=bool(result.success),
                solver_nnz=int(result.nnz),
                solver_residual_norm=float(result.residual_norm),
                solver_polynomial_residual=(
                    float(result.polynomial_residual)
                    if result.polynomial_residual is not None
                    else None
                ),
                solver_support=_normalized_support(result.support),
                solver_best_initialization_index=(
                    int(result.best_initialization_index)
                    if result.best_initialization_index is not None
                    else None
                ),
            )
        )
        return result

    def __enter__(self):
        mn_search.solve_double_vandermonde_polynomial_auto_init = self._wrapped
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        mn_search.solve_double_vandermonde_polynomial_auto_init = self._original


def _finite(values: Iterable[object]) -> list[float]:
    result = []
    for value in values:
        if value is not None:
            result.append(float(value))
    return result


def _summarize_grid_rows(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    analyzable = [row for row in rows if row.get("full_success") is not None]
    total = len(analyzable)
    stage_counts = Counter(str(row["earliest_certified_stage"]) for row in analyzable)
    exhaustive = sum(int(row["exhaustive_starts"]) for row in analyzable)
    adaptive = sum(int(row["adaptive_simulated_starts"]) for row in analyzable)
    saved = exhaustive - adaptive
    residual_differences = _finite(
        row.get("residual_difference") for row in analyzable
    )
    polynomial_differences = _finite(
        row.get("polynomial_residual_difference") for row in analyzable
    )
    requested_counts = {
        int(row["requested_n_starts"]) for row in analyzable
    } or {DEFAULT_N_STARTS}
    numeric_stages = sorted(
        {
            stage
            for requested in requested_counts
            for stage in adaptive_stage_checkpoints(requested)
        }
    )
    possible_stages = [str(stage) for stage in numeric_stages] + ["never"]
    return {
        "fixed_grid_auto_init_calls": len(rows),
        "analyzable_fixed_grid_calls": total,
        "earliest_certified_stage_distribution": {
            stage: {
                "count": stage_counts.get(stage, 0),
                "fraction": stage_counts.get(stage, 0) / total if total else 0.0,
            }
            for stage in possible_stages
        },
        "exhaustive_starts_total": exhaustive,
        "adaptive_simulated_starts_total": adaptive,
        "estimated_saved_full_start_pruning_calls": saved,
        "estimated_start_reduction_fraction": (
            saved / exhaustive if exhaustive else 0.0
        ),
        "success_match_count": sum(bool(row["success_matches"]) for row in analyzable),
        "nnz_match_count": sum(bool(row["nnz_matches"]) for row in analyzable),
        "support_match_count": sum(bool(row["support_matches"]) for row in analyzable),
        "best_initialization_index_match_count": sum(
            bool(row["best_initialization_index_matches"]) for row in analyzable
        ),
        "full_history_selection_matches_solver_count": sum(
            bool(row["full_history_selection_matches_solver"])
            for row in analyzable
        ),
        "mean_residual_difference": (
            statistics.fmean(residual_differences)
            if residual_differences
            else None
        ),
        "median_residual_difference": (
            statistics.median(residual_differences)
            if residual_differences
            else None
        ),
        "mean_polynomial_residual_difference": (
            statistics.fmean(polynomial_differences)
            if polynomial_differences
            else None
        ),
    }


def _group_summary(
    rows: Sequence[dict[str, object]], key: str
) -> dict[str, dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {
        label: _summarize_grid_rows(group)
        for label, group in sorted(groups.items())
    }


def _write_csv(rows: Sequence[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(payload: dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def select_diagnostic_cases(
    dataset: str = DEFAULT_DATASET,
    *,
    global_seed: int | None = None,
    difficulty: str | None = None,
) -> tuple[list[DoubleVandermondeBenchmarkCase], int]:
    """Return one existing manifest, optionally filtered by difficulty."""
    if dataset not in DEFAULT_GLOBAL_SEEDS:
        choices = ", ".join(DEFAULT_GLOBAL_SEEDS)
        raise ValueError(f"dataset must be one of: {choices}")
    if difficulty is not None and difficulty not in DIFFICULTY_CLASSES:
        choices = ", ".join(DIFFICULTY_CLASSES)
        raise ValueError(f"difficulty must be one of: {choices}")

    resolved_seed = (
        DEFAULT_GLOBAL_SEEDS[dataset]
        if global_seed is None
        else int(global_seed)
    )
    if dataset == "ablation":
        cases = generate_double_vandermonde_comparison_cases(resolved_seed)
    else:
        cases = generate_double_vandermonde_stability_cases(resolved_seed)

    if difficulty is not None:
        cases = [
            case for case in cases if case.difficulty_class == difficulty
        ]
    if not cases:
        qualifier = f" with difficulty={difficulty!r}" if difficulty else ""
        raise ValueError(f"dataset {dataset!r}{qualifier} contains no cases")
    return cases, resolved_seed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run full fixed-grid starts and diagnose offline adaptive "
            "multi-start stopping opportunities."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(DEFAULT_GLOBAL_SEEDS),
        default=DEFAULT_DATASET,
        help=(
            "Use the 60-case comparison/ablation manifest or the existing "
            "300-case stability manifest."
        ),
    )
    parser.add_argument(
        "--global-seed",
        type=int,
        help="Override the selected dataset's established default seed.",
    )
    parser.add_argument(
        "--difficulty",
        choices=DIFFICULTY_CLASSES,
        help="Keep only cases with this existing difficulty label.",
    )
    parser.add_argument("--n-starts", type=_positive_integer, default=DEFAULT_N_STARTS)
    parser.add_argument("--max-m", type=_positive_integer, default=DEFAULT_MAX_M)
    parser.add_argument("--max-n", type=_positive_integer, default=DEFAULT_MAX_N)
    parser.add_argument("--residual-tol", type=float, default=DEFAULT_RESIDUAL_TOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--limit",
        type=_positive_integer,
        help="Run only the first N deterministic cases for a smoke diagnostic.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases, resolved_seed = select_diagnostic_cases(
        args.dataset,
        global_seed=args.global_seed,
        difficulty=args.difficulty,
    )
    if args.limit is not None:
        cases = cases[: args.limit]

    details: list[dict[str, object]] = []
    case_summaries: list[dict[str, object]] = []
    capture = _AutoInitHistoryCapture()
    with capture:
        for case_number, case in enumerate(cases, start=1):
            print(f"[{case_number}/{len(cases)}] {case.case_id}")
            first_call = len(capture.calls)
            capture.set_case(case.case_id)
            try:
                benchmark_result = benchmark_double_vandermonde_case(
                    case,
                    max_m=args.max_m,
                    max_n=args.max_n,
                    n_starts=args.n_starts,
                    residual_tol=args.residual_tol,
                    catalecticant_guided_pruning=True,
                )
            finally:
                capture.clear_case()

            case_calls = capture.calls[first_call:]
            case_rows = [
                simulate_fixed_grid_adaptive(
                    call,
                    rank_lower_bound=benchmark_result.rank_lower_bound,
                    case=case,
                )
                for call in case_calls
            ]
            analyzable = [
                row for row in case_rows if row.get("full_success") is not None
            ]
            if analyzable:
                full_grid = select_auto_mn_candidate(analyzable, adaptive=False)
                adaptive_grid = select_auto_mn_candidate(analyzable, adaptive=True)
                full_certified = bool(
                    benchmark_result.rank_lower_bound is not None
                    and bool(full_grid["full_success"])
                    and int(full_grid["full_nnz"])
                    == benchmark_result.rank_lower_bound
                )
                adaptive_certified = bool(
                    benchmark_result.rank_lower_bound is not None
                    and bool(adaptive_grid["adaptive_success"])
                    and int(adaptive_grid["adaptive_nnz"])
                    == benchmark_result.rank_lower_bound
                )
                case_metrics = {
                    "full_auto_mn_selected_m": int(full_grid["m"]),
                    "full_auto_mn_selected_n": int(full_grid["n"]),
                    "adaptive_auto_mn_selected_m": int(adaptive_grid["m"]),
                    "adaptive_auto_mn_selected_n": int(adaptive_grid["n"]),
                    "auto_mn_selected_grid_matches": bool(
                        int(full_grid["m"]) == int(adaptive_grid["m"])
                        and int(full_grid["n"]) == int(adaptive_grid["n"])
                    ),
                    "full_auto_mn_nnz": int(full_grid["full_nnz"]),
                    "adaptive_auto_mn_nnz": int(
                        adaptive_grid["adaptive_nnz"]
                    ),
                    "auto_mn_nnz_matches": bool(
                        int(full_grid["full_nnz"])
                        == int(adaptive_grid["adaptive_nnz"])
                    ),
                    "full_auto_mn_certified": full_certified,
                    "adaptive_auto_mn_certified": adaptive_certified,
                    "auto_mn_certified_matches": bool(
                        full_certified == adaptive_certified
                    ),
                    "full_auto_mn_simulation_matches_solver": bool(
                        int(full_grid["m"]) == benchmark_result.selected_m
                        and int(full_grid["n"])
                        == benchmark_result.selected_n
                        and int(full_grid["full_nnz"])
                        == benchmark_result.recovered_nnz
                        and bool(full_grid["full_success"])
                        == benchmark_result.success
                    ),
                }
                for row in case_rows:
                    row.update(case_metrics)
            else:
                case_metrics = {
                    "full_auto_mn_selected_m": None,
                    "full_auto_mn_selected_n": None,
                    "adaptive_auto_mn_selected_m": None,
                    "adaptive_auto_mn_selected_n": None,
                    "auto_mn_selected_grid_matches": None,
                    "full_auto_mn_nnz": None,
                    "adaptive_auto_mn_nnz": None,
                    "auto_mn_nnz_matches": None,
                    "full_auto_mn_certified": False,
                    "adaptive_auto_mn_certified": False,
                    "auto_mn_certified_matches": True,
                    "full_auto_mn_simulation_matches_solver": None,
                }

            details.extend(case_rows)
            case_summaries.append(
                {
                    "case_id": case.case_id,
                    "difficulty_class": case.difficulty_class,
                    "rank_lower_bound": benchmark_result.rank_lower_bound,
                    "captured_fixed_grid_calls": len(case_calls),
                    "benchmark_success": benchmark_result.success,
                    "benchmark_selected_m": benchmark_result.selected_m,
                    "benchmark_selected_n": benchmark_result.selected_n,
                    "benchmark_recovered_nnz": benchmark_result.recovered_nnz,
                    **case_metrics,
                }
            )

    summary = {
        "diagnostic": "double_vandermonde_adaptive_multistart",
        "config": {
            "dataset": args.dataset,
            "difficulty_filter": args.difficulty,
            "global_seed": resolved_seed,
            "case_count": len(cases),
            "n_starts": args.n_starts,
            "stage_schedule": adaptive_stage_checkpoints(args.n_starts),
            "max_m": args.max_m,
            "max_n": args.max_n,
            "residual_tol": args.residual_tol,
            "workers": 1,
            "catalecticant_guided_pruning": True,
            "simulation_only": True,
        },
        "overall": _summarize_grid_rows(details),
        "by_case": _group_summary(details, "case_id"),
        "by_difficulty": _group_summary(details, "difficulty_class"),
        "closer_nodes": _summarize_grid_rows(
            [row for row in details if row["difficulty_class"] == "closer_nodes"]
        ),
        "auto_mn": {
            "case_count": len(case_summaries),
            "selected_grid_match_count": sum(
                item["auto_mn_selected_grid_matches"] is True
                for item in case_summaries
            ),
            "nnz_match_count": sum(
                item["auto_mn_nnz_matches"] is True for item in case_summaries
            ),
            "certified_status_match_count": sum(
                item["auto_mn_certified_matches"] is True
                for item in case_summaries
            ),
            "full_simulation_matches_solver_count": sum(
                item["full_auto_mn_simulation_matches_solver"] is True
                for item in case_summaries
            ),
            "cases": case_summaries,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / "details.csv"
    summary_path = args.output_dir / "summary.json"
    _write_csv(details, details_path)
    _write_json(summary, summary_path)

    overall = summary["overall"]
    print("Adaptive multi-start diagnostic summary")
    print(
        "  fixed-grid auto-init calls: "
        f"{overall['fixed_grid_auto_init_calls']}"
    )
    print(
        "  exhaustive/adaptive starts: "
        f"{overall['exhaustive_starts_total']}/"
        f"{overall['adaptive_simulated_starts_total']}"
    )
    print(
        "  estimated saved starts: "
        f"{overall['estimated_saved_full_start_pruning_calls']} "
        f"({overall['estimated_start_reduction_fraction']:.2%})"
    )
    print(f"  CSV:  {details_path}")
    print(f"  JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
