"""External cProfile entry point for the fixed Double Vandermonde baseline.

The frozen solver is not instrumented.  This script reuses the exact cases,
search bounds, and numerical settings from
``profile_double_vandermonde_performance.py`` and profiles only the existing
single-case benchmark call.
"""

import argparse
import cProfile
import io
import pstats
from pathlib import Path
from typing import Sequence

import profile_double_vandermonde_performance as baseline


PROFILE_DIR = baseline.OUTPUT_DIR / "profiles"
REPORT_LIMIT = 50
_CALL_CHAIN_PATTERNS = (
    "solve_double_vandermonde_auto_mn",
    "solve_varpro_pruning_multistart",
    "prune_support_with_variable_projection",
    "update_bc_variable_projection",
    "least_squares",
    "lstsq",
    "build_double_vandermonde_matrix",
)


def _write_text_report(
    profile_path: Path,
    report_path: Path,
    sort_key: pstats.SortKey,
) -> None:
    """Write the top functions plus explicit solver-chain entries."""
    stream = io.StringIO()
    stats = pstats.Stats(str(profile_path), stream=stream)
    stats.strip_dirs().sort_stats(sort_key)
    stream.write(
        f"Top {REPORT_LIMIT} functions sorted by {sort_key.value}\n"
        f"{'=' * 72}\n"
    )
    stats.print_stats(REPORT_LIMIT)
    stream.write("\nTargeted Double Vandermonde call-chain entries\n")
    stream.write(f"{'=' * 72}\n")
    for pattern in _CALL_CHAIN_PATTERNS:
        stream.write(f"\n[{pattern}]\n")
        stats.print_stats(pattern)
    report_path.write_text(stream.getvalue(), encoding="utf-8")


def _write_profile_reports(profile_path: Path) -> None:
    """Create cumulative-time and internal-time reports for one profile."""
    stem = profile_path.stem
    _write_text_report(
        profile_path,
        profile_path.with_name(f"{stem}_cumulative.txt"),
        pstats.SortKey.CUMULATIVE,
    )
    _write_text_report(
        profile_path,
        profile_path.with_name(f"{stem}_tottime.txt"),
        pstats.SortKey.TIME,
    )


def _profile_case(
    label: str,
    case,
    max_m: int,
    max_n: int,
) -> Path:
    """Profile one fixed case without changing the benchmark implementation."""
    profile_path = PROFILE_DIR / f"{case.case_id}.prof"
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        result = baseline.benchmark_double_vandermonde_case(
            case,
            max_m=max_m,
            max_n=max_n,
            n_starts=baseline.N_STARTS,
            residual_tol=baseline.RESIDUAL_TOL,
        )
    finally:
        profiler.disable()
        profiler.dump_stats(str(profile_path))

    _write_profile_reports(profile_path)
    print(
        f"{label}: {case.case_id}, success={result.success}, "
        f"runtime={result.runtime_seconds:.6f}s, profile={profile_path}"
    )
    return profile_path


def _merge_profiles(profile_paths: list[Path]) -> Path:
    """Merge existing per-case stats without executing any case a second time."""
    if not profile_paths:
        raise ValueError("At least one profile is required for aggregation.")
    merged = pstats.Stats(str(profile_paths[0]))
    for profile_path in profile_paths[1:]:
        merged.add(str(profile_path))
    all_cases_path = PROFILE_DIR / "all_cases.prof"
    merged.dump_stats(str(all_cases_path))
    _write_profile_reports(all_cases_path)
    return all_cases_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile the fixed pre-optimization Double Vandermonde cases."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--case",
        metavar="CASE_ID",
        help="Profile exactly one fixed representative case.",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="Profile all five fixed cases and merge their statistics.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if baseline.WORKERS != 1:
        raise RuntimeError("Hotspot profiling must use workers=1.")

    fixed_cases = baseline.fixed_performance_cases()
    by_case_id = {entry[2].case_id: entry for entry in fixed_cases}
    if args.case is not None:
        try:
            selected = [by_case_id[args.case]]
        except KeyError as error:
            choices = ", ".join(by_case_id)
            raise SystemExit(
                f"Unknown fixed case_id {args.case!r}. Choose one of: {choices}"
            ) from error
    else:
        selected = fixed_cases

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Profiling {len(selected)} fixed case(s): workers={baseline.WORKERS}, "
        f"n_starts={baseline.N_STARTS}, "
        f"residual_tol={baseline.RESIDUAL_TOL:.1e}"
    )
    profile_paths = [
        _profile_case(label, case, max_m, max_n)
        for label, _, case, max_m, max_n in selected
    ]
    if args.all:
        all_cases_path = _merge_profiles(profile_paths)
        print(f"Merged all-case profile: {all_cases_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
