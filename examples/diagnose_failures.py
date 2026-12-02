"""Failure diagnostics for the ternary Waring baseline solver.

Re-runs the seed=2026 benchmark and traces each pipeline step
for the failing cases.

Run with:
    python examples/diagnose_failures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from ternary_waring.benchmark import (
    generate_benchmark_cases,
    benchmark_case,
    diagnose_case,
)


def main() -> None:
    degrees = [3, 4, 5]
    ranks = [1, 2, 3]
    samples_per_setting = 3
    seed = 2026

    print("=" * 70)
    print("Ternary Waring -- Baseline Failure Diagnostics")
    print("=" * 70)
    print(f"  seed = {seed}")
    print()

    cases = generate_benchmark_cases(degrees, ranks, samples_per_setting, seed=seed)

    # Identify failures.
    failures = []
    for idx, (poly, planted_rank, weights, factors) in enumerate(cases):
        rec = benchmark_case(poly, planted_terms=planted_rank)
        if not rec.success:
            failures.append((idx, poly, planted_rank, weights, factors))

    print(f"Total cases: {len(cases)}")
    print(f"Failures:    {len(failures)}")
    print()

    # Diagnose each failure.
    for case_idx, (orig_idx, poly, planted_rank, weights, factors) in enumerate(failures):
        print("-" * 70)
        print(f"Failure #{case_idx + 1}:  case_id={orig_idx}, d={poly.degree}, r={planted_rank}")
        print(f"  Planted factors:  {factors}")
        print(f"  Planted weights:  {[w.real for w in weights]}")
        print()

        diag = diagnose_case(poly, planted_rank, weights, factors)

        print(f"  Lower bound:    {diag.lower_bound}")
        print(f"  Ranks by p:     {diag.ranks_by_p}")
        print(f"  Furthest stage: {diag.furthest_stage}")
        print(f"  First failure:  {diag.first_failure_stage}")
        print(f"  Failure chart:  {diag.first_failure_chart}")
        print(f"  Failure p:      {diag.first_failure_p}")
        print(f"  Repeated eig:   {diag.is_repeated_eigenvalue}")
        print()

        # Best combo detail.
        best_trace = None
        best_count = -1
        for trace in diag.traces:
            ok = sum(1 for s in trace["stages"] if s.success)
            if ok > best_count:
                best_count = ok
                best_trace = trace

        if best_trace:
            print(f"  Best combo: chart={best_trace['chart']}, p={best_trace['p']}, rank={best_trace['rank']}")
            for s in best_trace["stages"]:
                status = "OK" if s.success else "FAIL"
                extra = ""
                if s.commutator_norm is not None:
                    extra += f" |[My,Mz]|={s.commutator_norm:.2e}"
                if s.my_eigenvalues is not None:
                    eig_str = ", ".join(f"{v.real:.3f}" for v in s.my_eigenvalues)
                    extra += f" | eig(My)=[{eig_str}]"
                if s.min_eigenvalue_gap is not None:
                    extra += f" | min_gap={s.min_eigenvalue_gap:.2e}"
                if s.mz_eigenvalues is not None:
                    eig_z_str = ", ".join(f"{v.real:.3f}" for v in s.mz_eigenvalues)
                    extra += f" | eig(Mz)=[{eig_z_str}]"
                if s.affine_points is not None:
                    pts = ", ".join(f"({y:.3f},{z:.3f})" for y, z in s.affine_points)
                    extra += f" | points=[{pts}]"
                if s.residual is not None:
                    extra += f" | resid={s.residual:.2e}"
                err = f" -- {s.error_type}: {s.error_message[:80]}" if s.error_type else ""
                print(f"    [{status}] {s.stage}{extra}{err}")

        # Brief all-combo summary.
        print()
        print(f"  All chart/p/rank combos ({len(diag.traces)} total):")
        for t in diag.traces:
            ok = sum(1 for s in t["stages"] if s.success)
            fail_stage = next((s.stage for s in t["stages"] if not s.success), "all_ok")
            print(f"    chart={t['chart']}, p={t['p']}, r={t['rank']}: {ok}/8 stages, fail at {fail_stage}")
        print()

    # Summary.
    print("=" * 70)
    print("Failure cause summary")
    print("=" * 70)

    cause_counts: dict[str, int] = {}
    for case_idx, (orig_idx, poly, planted_rank, weights, factors) in enumerate(failures):
        diag = diagnose_case(poly, planted_rank, weights, factors)
        cause = diag.first_failure_stage
        if diag.is_repeated_eigenvalue:
            cause = "E_joint_eigen (repeated eig)"
        cause_counts[cause] = cause_counts.get(cause, 0) + 1

    for cause, count in sorted(cause_counts.items(), key=lambda x: -x[1]):
        print(f"  {cause}: {count} case(s)")


if __name__ == "__main__":
    main()
