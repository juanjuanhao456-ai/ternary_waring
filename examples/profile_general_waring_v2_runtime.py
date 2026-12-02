"""Profile where the general-Waring-v2 16-start runtime is spent.

This diagnostic runs the existing auto-grid solver unchanged.  A temporary
wrapper around the fixed-grid auto-initialization call records wall time and
retains each in-memory result so its existing initialization history can be
analyzed.  The original callable is restored in ``finally``.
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ternary_waring.double_vandermonde_sparse import mn_search as mn_search_module  # noqa: E402
from ternary_waring.double_vandermonde_sparse.general_waring_cases import (  # noqa: E402
    GeneralWaringCase,
    generate_general_waring_pilot_cases,
)
from ternary_waring.double_vandermonde_sparse.solver import (  # noqa: E402
    _adaptive_start_checkpoints,
)
from ternary_waring.rank_diagnostics import (  # noqa: E402
    catalecticant_rank_lower_bound,
)


GLOBAL_SEED = 2060
N_STARTS = 16
OPTIMIZER_GTOL = 1e-12
RESIDUAL_TOL = 1e-8
INIT_SCALE = 1.0
CHECKPOINTS = (1, 2, 4, 8, 16)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "general_waring_v2_runtime_profile"
)


@dataclass
class GridCallCapture:
    """One transparently timed fixed-grid auto-initialization call."""

    m: int
    n: int
    runtime_seconds: float
    result: object


@dataclass
class GeneralWaringV2GridProfile:
    """One evaluated auto-grid candidate and its multi-start telemetry."""

    case_id: str
    degree: int
    difficulty_class: str
    m: int
    n: int
    selected: bool
    requested_n_starts: int
    executed_n_starts: int
    early_stopped: bool
    early_stop_stage: int | None
    early_stop_reason: str | None
    success: bool
    best_nnz: int
    best_residual: float
    rank_lower_bound: int | None
    certified: bool
    grid_runtime_seconds: float
    stop_category: str
    success_within_first_8: bool
    certified_within_first_8: bool
    continued_after_success_at_8: bool
    extra_starts_after_8: int


@dataclass
class GeneralWaringV2CaseProfile:
    """One general-Waring case with aggregate grid/start telemetry."""

    case_id: str
    degree: int
    planted_term_count: int
    difficulty_class: str
    success: bool
    selected_m: int
    selected_n: int
    recovered_nnz: int
    rank_lower_bound: int | None
    certified_optimal: bool
    case_runtime_seconds: float
    evaluated_grid_count: int
    capacity_skipped_grid_count: int
    certificate_skipped_grid_count: int
    total_requested_starts: int
    total_executed_starts: int
    early_stopped_grid_count: int
    full_16_grid_count: int


GRID_FIELDS = tuple(GeneralWaringV2GridProfile.__dataclass_fields__)
CASE_FIELDS = tuple(GeneralWaringV2CaseProfile.__dataclass_fields__)


def expected_checkpoints(n_starts: int = N_STARTS) -> tuple[int, ...]:
    """Return the solver's cumulative doubling checkpoints."""
    return _adaptive_start_checkpoints(n_starts)


@contextmanager
def capture_fixed_grid_calls() -> Iterator[list[GridCallCapture]]:
    """Time fixed-grid calls without changing their arguments or results."""
    original = mn_search_module.solve_double_vandermonde_polynomial_auto_init
    captures: list[GridCallCapture] = []

    def timed_call(*args: object, **kwargs: object) -> object:
        m = int(kwargs["m"] if "m" in kwargs else args[1])
        n = int(kwargs["n"] if "n" in kwargs else args[2])
        started = time.perf_counter()
        result = original(*args, **kwargs)
        captures.append(
            GridCallCapture(
                m=m,
                n=n,
                runtime_seconds=time.perf_counter() - started,
                result=result,
            )
        )
        return result

    mn_search_module.solve_double_vandermonde_polynomial_auto_init = timed_call
    try:
        yield captures
    finally:
        mn_search_module.solve_double_vandermonde_polynomial_auto_init = original


def _history_flags(
    history: Sequence[dict[str, object]],
    rank_lower_bound: int | None,
) -> tuple[bool, bool]:
    """Return success/certification flags for starts with index below eight."""
    first_eight = [
        entry for entry in history if int(entry["initialization_index"]) < 8
    ]
    success = any(bool(entry["success"]) for entry in first_eight)
    certified = bool(
        rank_lower_bound is not None
        and any(
            bool(entry["success"])
            and int(entry["nnz"]) == rank_lower_bound
            for entry in first_eight
        )
    )
    return success, certified


def classify_grid_stop(
    *,
    requested_n_starts: int,
    executed_n_starts: int,
    early_stopped: bool,
    early_stop_stage: int | None,
    success: bool,
    best_nnz: int,
    rank_lower_bound: int | None,
) -> str:
    """Classify why one grid stopped under the frozen adaptive policy."""
    if early_stopped:
        if early_stop_stage not in CHECKPOINTS[:-1]:
            raise ValueError("early stop must occur at a pre-budget checkpoint")
        return f"certified_at_{early_stop_stage}"
    if executed_n_starts != requested_n_starts:
        raise ValueError("non-early-stopped grid must consume its requested budget")
    if rank_lower_bound is None:
        return "full_budget_lower_bound_unavailable"
    if success and best_nnz == rank_lower_bound:
        return f"certified_at_{executed_n_starts}"
    if not success:
        return "full_budget_never_success"
    if best_nnz > rank_lower_bound:
        return "full_budget_success_but_nnz_above_lower_bound"
    return "full_budget_other"


def build_grid_profile(
    case: GeneralWaringCase,
    capture: GridCallCapture,
    grid_record: dict[str, object],
    rank_lower_bound: int | None,
) -> GeneralWaringV2GridProfile:
    """Combine one grid-history row with its captured full result."""
    result = capture.result
    requested = int(result.requested_n_starts)
    executed = int(result.executed_n_starts)
    success_first_8, certified_first_8 = _history_flags(
        result.history, rank_lower_bound
    )
    if certified_first_8 and executed == N_STARTS:
        raise RuntimeError(
            "adaptive invariant violated: a grid certified within the first "
            "eight starts still executed all 16"
        )
    early_stopped = bool(result.early_stopped)
    stop_category = classify_grid_stop(
        requested_n_starts=requested,
        executed_n_starts=executed,
        early_stopped=early_stopped,
        early_stop_stage=result.early_stop_stage,
        success=bool(result.success),
        best_nnz=int(result.nnz),
        rank_lower_bound=rank_lower_bound,
    )
    return GeneralWaringV2GridProfile(
        case_id=case.case_id,
        degree=case.degree,
        difficulty_class=case.difficulty_class,
        m=capture.m,
        n=capture.n,
        selected=bool(grid_record["selected"]),
        requested_n_starts=requested,
        executed_n_starts=executed,
        early_stopped=early_stopped,
        early_stop_stage=result.early_stop_stage,
        early_stop_reason=result.early_stop_reason,
        success=bool(result.success),
        best_nnz=int(result.nnz),
        best_residual=float(result.residual_norm),
        rank_lower_bound=rank_lower_bound,
        certified=bool(
            result.success
            and rank_lower_bound is not None
            and result.nnz == rank_lower_bound
        ),
        grid_runtime_seconds=float(capture.runtime_seconds),
        stop_category=stop_category,
        success_within_first_8=success_first_8,
        certified_within_first_8=certified_first_8,
        continued_after_success_at_8=bool(success_first_8 and executed == N_STARTS),
        extra_starts_after_8=max(executed - 8, 0),
    )


def profile_case(
    case: GeneralWaringCase,
) -> tuple[GeneralWaringV2CaseProfile, list[GeneralWaringV2GridProfile]]:
    """Run one unchanged v2 case and extract all in-memory telemetry."""
    lower_bound, _ = catalecticant_rank_lower_bound(case.polynomial)
    started = time.perf_counter()
    with capture_fixed_grid_calls() as captures:
        result = mn_search_module.solve_double_vandermonde_auto_mn(
            case.polynomial,
            max_m=case.search_max_m,
            max_n=case.search_max_n,
            n_starts=N_STARTS,
            seed=case.case_seed,
            init_scale=INIT_SCALE,
            residual_tol=RESIDUAL_TOL,
            rank_lower_bound=lower_bound,
            catalecticant_guided_pruning=True,
            adaptive_multistart=True,
            optimizer_gtol=OPTIMIZER_GTOL,
        )
    case_runtime = time.perf_counter() - started

    evaluated_records = [
        record for record in result.grid_history if bool(record["evaluated"])
    ]
    if len(captures) != len(evaluated_records):
        raise RuntimeError("captured fixed-grid calls do not match grid_history")
    capture_by_grid = {(capture.m, capture.n): capture for capture in captures}
    if len(capture_by_grid) != len(captures):
        raise RuntimeError("a fixed grid was evaluated more than once")
    grid_profiles = [
        build_grid_profile(
            case,
            capture_by_grid[(int(record["m"]), int(record["n"]))],
            record,
            lower_bound,
        )
        for record in evaluated_records
    ]
    capacity_skipped = sum(
        record.get("skip_reason") == "capacity_below_rank_lower_bound"
        for record in result.grid_history
    )
    certificate_skipped = sum(
        record.get("skip_reason") == "structurally_worse_than_certified_candidate"
        for record in result.grid_history
    )
    case_profile = GeneralWaringV2CaseProfile(
        case_id=case.case_id,
        degree=case.degree,
        planted_term_count=case.planted_term_count,
        difficulty_class=case.difficulty_class,
        success=bool(result.success),
        selected_m=int(result.selected_m),
        selected_n=int(result.selected_n),
        recovered_nnz=int(result.nnz),
        rank_lower_bound=int(lower_bound),
        certified_optimal=bool(result.success and result.nnz == lower_bound),
        case_runtime_seconds=float(case_runtime),
        evaluated_grid_count=len(grid_profiles),
        capacity_skipped_grid_count=int(capacity_skipped),
        certificate_skipped_grid_count=int(certificate_skipped),
        total_requested_starts=sum(
            profile.requested_n_starts for profile in grid_profiles
        ),
        total_executed_starts=sum(
            profile.executed_n_starts for profile in grid_profiles
        ),
        early_stopped_grid_count=sum(
            profile.early_stopped for profile in grid_profiles
        ),
        full_16_grid_count=sum(
            profile.executed_n_starts == N_STARTS for profile in grid_profiles
        ),
    )
    return case_profile, grid_profiles


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator / denominator) if denominator else None


def _group_grid_profiles(
    records: Sequence[GeneralWaringV2GridProfile],
) -> dict[str, int | float | None]:
    runtimes = [record.grid_runtime_seconds for record in records]
    return {
        "grid_count": len(records),
        "executed_starts": sum(record.executed_n_starts for record in records),
        "requested_starts": sum(record.requested_n_starts for record in records),
        "extra_starts_after_8": sum(record.extra_starts_after_8 for record in records),
        "total_runtime_seconds": float(sum(runtimes)),
        "median_runtime_seconds": (
            float(statistics.median(runtimes)) if runtimes else None
        ),
    }


def summarize_profiles(
    cases: Sequence[GeneralWaringV2CaseProfile],
    grids: Sequence[GeneralWaringV2GridProfile],
) -> dict[str, object]:
    """Aggregate start usage, stop causes, and runtime across dimensions."""
    total_requested = sum(case.total_requested_starts for case in cases)
    total_executed = sum(case.total_executed_starts for case in cases)
    extra_starts = sum(grid.extra_starts_after_8 for grid in grids)
    stop_categories = sorted({grid.stop_category for grid in grids})

    def grouped(attribute: str) -> dict[str, object]:
        values = sorted({getattr(grid, attribute) for grid in grids})
        return {
            str(value): _group_grid_profiles(
                [grid for grid in grids if getattr(grid, attribute) == value]
            )
            for value in values
        }

    return {
        "configuration": {
            "global_seed": GLOBAL_SEED,
            "n_starts": N_STARTS,
            "optimizer_gtol": OPTIMIZER_GTOL,
            "residual_tol": RESIDUAL_TOL,
            "catalecticant_guided_pruning": True,
            "adaptive_multistart": True,
            "checkpoints": CHECKPOINTS,
        },
        "total_cases": len(cases),
        "total_evaluated_grids": len(grids),
        "total_requested_starts": total_requested,
        "total_executed_starts": total_executed,
        "executed_start_saving_fraction": _ratio(
            total_requested - total_executed, total_requested
        ),
        "early_stop_stage_distribution": {
            str(stage): sum(grid.stop_category == f"certified_at_{stage}" for grid in grids)
            for stage in CHECKPOINTS
        },
        "full_16_grid_count": sum(
            grid.executed_n_starts == N_STARTS for grid in grids
        ),
        "full_16_grid_fraction": _ratio(
            sum(grid.executed_n_starts == N_STARTS for grid in grids), len(grids)
        ),
        "continued_after_success_at_8_grid_count": sum(
            grid.continued_after_success_at_8 for grid in grids
        ),
        "full_budget_reason_distribution": {
            category: sum(grid.stop_category == category for grid in grids)
            for category in stop_categories
            if category.startswith("full_budget_")
        },
        "extra_starts_after_8": extra_starts,
        "extra_starts_fraction": _ratio(extra_starts, total_executed),
        "by_degree": grouped("degree"),
        "by_difficulty": grouped("difficulty_class"),
        "by_selected_status": {
            "selected": _group_grid_profiles([grid for grid in grids if grid.selected]),
            "non_selected": _group_grid_profiles(
                [grid for grid in grids if not grid.selected]
            ),
        },
    }


def _write_csv(records: Sequence[object], fields: tuple[str, ...], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile general-Waring-v2 adaptive multi-start runtime."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if expected_checkpoints() != CHECKPOINTS:
        raise RuntimeError("solver adaptive checkpoints differ from the v2 profile")
    manifest = generate_general_waring_pilot_cases(global_seed=GLOBAL_SEED)
    case_profiles: list[GeneralWaringV2CaseProfile] = []
    grid_profiles: list[GeneralWaringV2GridProfile] = []
    for index, case in enumerate(manifest, start=1):
        print(f"[{index}/{len(manifest)}] {case.case_id}")
        case_profile, case_grids = profile_case(case)
        case_profiles.append(case_profile)
        grid_profiles.extend(case_grids)
        print(
            f"  success={case_profile.success}, "
            f"executed={case_profile.total_executed_starts}/"
            f"{case_profile.total_requested_starts}, "
            f"runtime={case_profile.case_runtime_seconds:.3f}s"
        )

    output_dir = args.output_dir.resolve()
    _write_csv(case_profiles, CASE_FIELDS, output_dir / "cases.csv")
    _write_csv(grid_profiles, GRID_FIELDS, output_dir / "grids.csv")
    (output_dir / "summary.json").write_text(
        json.dumps(
            summarize_profiles(case_profiles, grid_profiles),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
