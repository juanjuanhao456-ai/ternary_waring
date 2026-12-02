"""Synthetic benchmark dry run (18 cases only).

Run with:
    python examples/run_synthetic_benchmark_dry.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.benchmark_generators import generate_synthetic_cases
from ternary_waring.benchmark_runner import (
    run_synthetic_benchmark,
    summarize_synthetic_benchmark,
)


def main() -> None:
    degrees = [3, 4]
    ranks = [1, 2, 3]
    samples_per_setting = 3
    global_seed = 2026

    print("=" * 80)
    print("Synthetic Benchmark -- Dry Run (18 cases)")
    print("=" * 80)
    print(f"  degrees = {degrees}")
    print(f"  ranks   = {ranks}")
    print(f"  samples = {samples_per_setting} per (d, r)")
    print(f"  seed    = {global_seed}")
    print()

    cases = generate_synthetic_cases(degrees, ranks, samples_per_setting, global_seed=global_seed)
    results = run_synthetic_benchmark(cases)

    # Per-case table.
    header = (
        f"{'case_id':<18} {'d':>2} {'r':>2} {'cert':>5} {'ok':>5} "
        f"{'rec_r':>5} {'rc':>5} {'p':>3} {'ch':>3} {'residual':>11} "
        f"{'time':>8} {'fail_stage':>22}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        cert = "T" if r.rank_certified else "F"
        ok = "T" if r.solver_success else "F"
        rec_r = str(r.recovered_rank) if r.recovered_rank is not None else "-"
        rc = "T" if r.rank_correct is True else ("F" if r.rank_correct is False else "-")
        p = str(r.selected_p) if r.selected_p is not None else "-"
        ch = r.selected_chart if r.selected_chart else "-"
        resid = f"{r.residual:.2e}" if r.residual is not None else "-"
        rt = f"{r.runtime_seconds:.3f}s"
        fail = r.failure_stage if r.failure_stage else "-"
        print(
            f"{r.case_id:<18} {r.degree:>2} {r.true_rank:>2} {cert:>5} {ok:>5} "
            f"{rec_r:>5} {rc:>5} {p:>3} {ch:>3} {resid:>11} "
            f"{rt:>8} {fail:<22}"
        )

    # Summary.
    summary = summarize_synthetic_benchmark(results)
    print()
    print("=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"  Total cases:            {summary['total']}")
    print(f"  Certified:               {summary['certified']}")
    print(f"  Solver successes:        {summary['solver_successes']}")
    print(f"  Solver failures:         {summary['solver_failures']}")
    print(f"  Rank correct:            {summary['rank_correct']}")
    print(f"  Reconstruction verified: {summary['reconstruction_verified']}")
    print(f"  Success rate:            {summary['success_rate']:.2%}")
    print(f"  Rank accuracy:           {summary['rank_accuracy']:.2%}")
    if summary["mean_residual"] is not None:
        print(f"  Mean residual:           {summary['mean_residual']:.2e}")
    if summary["mean_runtime"] is not None:
        print(f"  Mean runtime:            {summary['mean_runtime']:.3f} s")

    # Per (d, r) breakdown.
    print()
    print("  Per (degree, rank):")
    print(f"    {'(d,r)':<10} {'total':>6} {'success':>8} {'cert':>6} {'rate':>8}")
    print(f"    {'-'*10} {'-'*6} {'-'*8} {'-'*6} {'-'*8}")
    for (d, r), v in summary["by_dr"].items():
        print(f"    ({d},{r})     {v['total']:>6} {v['success']:>8} {v['certified']:>6} {v['rate']:>7.1%}")

    # Failure stage counts.
    print()
    stage_counts = summary["failure_stage_counts"]
    if stage_counts:
        print("  Failure stage counts:")
        for stage, count in sorted(stage_counts.items(), key=lambda x: -x[1]):
            print(f"    {stage}: {count}")
    else:
        print("  No failures in this dry run.")


if __name__ == "__main__":
    main()

