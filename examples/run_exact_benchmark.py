"""Smoke benchmark for the ternary Waring baseline solver.

Run with:
    python examples/run_exact_benchmark.py
"""

import sys
from pathlib import Path

# Allow running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.benchmark import run_exact_benchmark, summarize_benchmark


def main() -> None:
    degrees = [3, 4, 5]
    ranks = [1, 2, 3]
    samples_per_setting = 3
    seed = 2026

    print("=" * 60)
    print("Ternary Waring -- Exact Baseline Smoke Benchmark")
    print("=" * 60)
    print(f"  degrees = {degrees}")
    print(f"  ranks   = {ranks}")
    print(f"  samples = {samples_per_setting} per (d, r)")
    print(f"  seed    = {seed}")
    print()

    results = run_exact_benchmark(
        degrees=degrees,
        ranks=ranks,
        samples_per_setting=samples_per_setting,
        seed=seed,
    )

    summary = summarize_benchmark(results)

    print(f"Total cases:           {summary['total']}")
    print(f"Certified (LB == r):   {summary['certified']}")
    print(f"Successful:            {summary['successful']}")
    print(f"Overall success rate:  {summary['overall_success_rate']:.2%}")
    print(f"Certified success rate:{summary['certified_success_rate']:.2%}")
    if summary["mean_residual"] is not None:
        print(f"Mean residual:         {summary['mean_residual']:.2e}")
    if summary["mean_runtime"] is not None:
        print(f"Mean runtime:          {summary['mean_runtime']:.3f} s")
    print()

    # Per (d, r) breakdown.
    print("Per (degree, rank):")
    print(f"  {'(d,r)':<10} {'total':>6} {'success':>8} {'rate':>8}")
    print(f"  {'-'*10} {'-'*6} {'-'*8} {'-'*8}")
    for (d, r), v in summary["by_dr"].items():
        print(f"  ({d},{r})     {v['total']:>6} {v['success']:>8} {v['rate']:>7.1%}")

    # Failures.
    failures = [r for r in results if not r.success]
    if failures:
        print()
        print(f"Failures ({len(failures)}):")
        for f_rec in failures:
            d = f_rec.degree
            rk = f_rec.planted_terms
            err = f_rec.error_type or "unknown"
            msg = (f_rec.error_message or "")[:80]
            print(f"  d={d}, r={rk}: {err} -- {msg}")
    else:
        print()
        print("No failures!")


if __name__ == "__main__":
    main()
