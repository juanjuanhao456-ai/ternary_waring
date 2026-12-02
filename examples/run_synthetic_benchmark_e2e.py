"""Synthetic benchmark end-to-end run (18 cases) with CSV export and analysis.

Run with:
    python examples/run_synthetic_benchmark_e2e.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.benchmark_generators import generate_synthetic_cases
from ternary_waring.benchmark_runner import (
    analyze_benchmark_results,
    run_synthetic_benchmark,
    write_analysis_summary_csv,
    write_benchmark_results_csv,
)


def main() -> None:
    degrees = [3, 4]
    ranks = [1, 2, 3]
    samples_per_setting = 3
    global_seed = 2026

    # Output directory.
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results", "dry_run")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("Synthetic Benchmark -- End-to-End Run (18 cases)")
    print("=" * 70)
    print(f"  degrees = {degrees}")
    print(f"  ranks   = {ranks}")
    print(f"  samples = {samples_per_setting} per (d, r)")
    print(f"  seed    = {global_seed}")
    print(f"  output  = {os.path.abspath(results_dir)}")
    print()

    # 1. Generate.
    cases = generate_synthetic_cases(degrees, ranks, samples_per_setting, global_seed=global_seed)
    print(f"Generated {len(cases)} cases.")

    # 2. Run solver.
    results = run_synthetic_benchmark(cases)
    print(f"Solver complete.")

    # 3. Write raw CSV.
    raw_csv = os.path.join(results_dir, "raw_results.csv")
    write_benchmark_results_csv(results, raw_csv)
    print(f"Raw CSV:   {raw_csv}")

    # 4. Analyze.
    analysis = analyze_benchmark_results(results)
    ov = analysis["overall"]

    print()
    print("--- Key Metrics ---")
    print(f"  Total:                  {ov['total_cases']}")
    print(f"  Certified:               {ov['certified_cases']}")
    print(f"  Solver successes:        {ov['solver_successes']}")
    print(f"  Solver failures:         {ov['solver_failures']}")
    print(f"  Rank accuracy:           {ov['rank_accuracy_among_successes']:.2%}" if ov['rank_accuracy_among_successes'] is not None else "  Rank accuracy:           N/A")
    print(f"  Reconstruction verified: {ov['reconstruction_verified_count']}")
    print(f"  Median runtime:          {ov['median_runtime_seconds']:.4f} s" if ov['median_runtime_seconds'] is not None else "  Median runtime:          N/A")
    print(f"  Median residual:         {ov['median_residual']:.2e}" if ov['median_residual'] is not None else "  Median residual:         N/A")

    # 5. Write analysis CSVs.
    paths = write_analysis_summary_csv(analysis, results_dir)
    print()
    print("--- Output Files ---")
    for name, path in paths.items():
        print(f"  {name}:  {path}")

    # 6. Failure taxonomy.
    print()
    ft = analysis["failure_taxonomy"]
    if ft["total_failures"] > 0:
        print(f"Failure stages ({ft['total_failures']} failures):")
        for stage, count in sorted(ft["counts"].items(), key=lambda x: -x[1]):
            pct = ft["percentages"].get(stage)
            pct_str = f" ({pct:.1%})" if pct is not None else ""
            print(f"  {stage}: {count}{pct_str}")
    else:
        print("No failures in this run.")


if __name__ == "__main__":
    main()
