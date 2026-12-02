"""Formal benchmark runner (Step 6A/6B).

Usage:
    python examples/run_formal_benchmark.py --dry-run   # 2 cells x 2 cases
    python examples/run_formal_benchmark.py             # full 1050 cases (Step 6B)

The formal benchmark uses seed=2027 (hold-out) and the frozen
42-cell grid defined in FORMAL_CELLS.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.formal_benchmark import (
    FormalBenchmarkConfig,
    assert_git_clean_for_formal_run,
    run_formal_benchmark,
    validate_formal_results,
)
from ternary_waring.benchmark_runner import (
    analyze_benchmark_results,
    summarize_synthetic_benchmark,
    write_analysis_summary_csv,
)


def main() -> None:
    dry = "--dry-run" in sys.argv

    if dry:
        config = FormalBenchmarkConfig(
            experiment_name="formal_dry_run",
            global_seed=2027,
            cells=[(3, 1), (4, 1)],
            samples_per_cell=2,
        )
        results_dir = os.path.join(
            os.path.dirname(__file__), "..", "results", "formal_dry_run",
        )
    else:
        config = FormalBenchmarkConfig()
        results_dir = os.path.join(
            os.path.dirname(__file__), "..", "results", "formal_seed2027",
        )

    # ---- Git cleanliness check (full run only) ----
    if not dry:
        assert_git_clean_for_formal_run()

    # ---- Run ----
    results = run_formal_benchmark(config, results_dir)

    # ---- Validate ----
    report = validate_formal_results(results, config)
    print()
    print("=" * 60)
    print("Integrity Check")
    print("=" * 60)
    print(f"  complete:    {report['complete']}")
    print(f"  total:       {report['total']}")
    print(f"  expected:    {report['expected']}")
    print(f"  duplicates:  {report['duplicates']}")
    print(f"  missing:     {report['missing']}")
    print(f"  unexpected:  {report['unexpected']}")
    if report["issues"]:
        for issue in report["issues"]:
            print(f"  ! {issue}")

    # ---- Summarize ----
    summary = summarize_synthetic_benchmark(results)
    print()
    print(f"  Solver success:  {summary['solver_successes']}")
    print(f"  Solver failure:  {summary['solver_failures']}")
    print(f"  Success rate:    {summary['success_rate']:.2%}" if summary['success_rate'] else "  Success rate:    N/A")

    # Write analysis CSVs.
    analysis = analyze_benchmark_results(results)
    write_analysis_summary_csv(analysis, results_dir)

    print()
    print(f"Output: {os.path.abspath(results_dir)}")
    for name in ["case_manifest.csv", "raw_results.csv", "overall_summary.csv"]:
        p = os.path.join(results_dir, name)
        if os.path.isfile(p):
            print(f"  {name}")


if __name__ == "__main__":
    main()


