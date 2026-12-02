"""Human-readable failure characterization report.

Reads the frozen formal benchmark results and the Step 7A analysis
outputs, then prints a structured report suitable for human review.

Run with:
    .\\venv\\Scripts\\python.exe examples\\analyze_formal_failures.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.benchmark_runner import read_benchmark_results_csv
from ternary_waring.failure_analysis import (
    build_failure_dataset,
    c_quotient_basis_message_taxonomy,
    c_failure_concentration,
    characterize_joint_eigen_failures,
    compute_failure_rates_by_dr,
    compute_success_transitions,
    find_repeated_eigenvalue_discrepancy,
    report_f_weights_case,
)

FORMAL_DIR = "results/formal_seed2027"
ANALYSIS_DIR = "results/failure_characterization_seed2027"


def hr(title: str) -> None:
    """Print a section header."""
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def sub(title: str) -> None:
    """Print a subsection header."""
    print()
    print(f"--- {title} ---")


def main() -> None:
    hr("Step 7A: Formal Failure Characterization Report")

    # 1. Formal data integrity
    hr("1. Formal Data Integrity")

    csv_path = os.path.join(FORMAL_DIR, "raw_results.csv")
    results = read_benchmark_results_csv(csv_path)
    total = len(results)
    successes = sum(1 for r in results if r.solver_success)
    failures = total - successes
    certified = sum(1 for r in results if r.rank_certified)
    uncertified = total - certified
    rank_correct = sum(1 for r in results if r.rank_correct is True)

    checksums_path = os.path.join(FORMAL_DIR, "CHECKSUMS.sha256")
    if os.path.isfile(checksums_path):
        with open(checksums_path, "r") as fh:
            checksum_line = fh.readline().strip()
        print(f"  raw_results.csv SHA256: {checksum_line.split()[0]}")
    else:
        print("  WARNING: CHECKSUMS.sha256 not found!")

    print(f"  Total cases:      {total}  (expected 1125)")
    print(f"  Solver successes: {successes}  (expected 494)")
    print(f"  Solver failures:  {failures}  (expected 631)")
    print(f"  Certified:        {certified}  (expected 1117)")
    print(f"  Uncertified:      {uncertified}  (expected 8)")
    print(f"  Success rate:     {successes / total * 100:.2f}%")
    print(f"  Rank accuracy:    {rank_correct / successes * 100:.2f}% among successes")
    consistency = (
        total == 1125 and successes == 494 and failures == 631
        and certified == 1117 and uncertified == 8
    )
    print(f"  Counts consistent with manifest: {consistency}")

    # 2. Failure probability by degree/rank
    hr("2. Failure Probability by Degree/Rank")

    failure_rates = compute_failure_rates_by_dr(results)
    print()
    print(f"  {'d':>3} {'r':>4} {'N':>4} {'success':>8} {'fail':>6} {'fail_rate':>10} {'C_rate':>8} {'E_rate':>8}")
    print(f"  {'-'*3} {'-'*4} {'-'*4} {'-'*8} {'-'*6} {'-'*10} {'-'*8} {'-'*8}")
    for row in failure_rates:
        d = row["degree"]
        rk = row["true_rank"]
        n = row["N"]
        sc = row["success_count"]
        fc = row["failure_count"]
        fr = row["failure_rate"]
        cr = row["C_quotient_basis_failure_rate"]
        er = row["E_joint_eigen_failure_rate"]
        marker = ""
        if fr is not None and fr == 1.0:
            marker = " ***"
        elif fr is not None and fr >= 0.5:
            marker = "  * "
        print(
            f"  {d:3d} {rk:4d} {n:4d} {sc:8d} {fc:6d} "
            f"{fr:10.2f} {cr:8.2f} {er:8.2f}{marker}"
        )

    # 3. Empirical success transitions
    hr("3. Empirical Success Transitions")

    transitions = compute_success_transitions(results)
    print()
    print(f"  {'d':>3} {'<80% at r':>10} {'<50% at r':>10} {'0% at r':>10}  success_rate_sequence")
    print(f"  {'-'*3} {'-'*10} {'-'*10} {'-'*10}  {'-'*20}")
    for t in transitions:
        d = t["degree"]
        t80 = str(t["empirical_success_transition_80pct"]) if t["empirical_success_transition_80pct"] is not None else "-"
        t50 = str(t["empirical_success_transition_50pct"]) if t["empirical_success_transition_50pct"] is not None else "-"
        t0 = str(t["empirical_success_transition_0pct"]) if t["empirical_success_transition_0pct"] is not None else "-"
        seq = ",".join(str(v) if v is not None else "-" for v in t["success_rate_sequence"])
        print(f"  {d:3d} {t80:>10} {t50:>10} {t0:>10}  [{seq}]")
    print()
    print("  NOTE: These are empirical transition points, not theoretical bounds.")

    # 4. C_quotient_basis characterization
    hr("4. C_quotient_basis Failure Characterization (482 cases)")

    failures_list = build_failure_dataset(results)
    c_messages = c_quotient_basis_message_taxonomy(failures_list)
    c_conc = c_failure_concentration(failures_list)

    print()
    print("  Message taxonomy (normalized):")
    print(f"  {'exception':>20} {'count':>6} {'% of C':>8}  reason (normalized)")
    print(f"  {'-'*20} {'-'*6} {'-'*8}  {'-'*40}")
    for msg in c_messages[:5]:
        print(
            f"  {msg['exception_type']:>20} {msg['count']:6d} "
            f"{msg['percentage_of_C_failures']*100:7.1f}%  "
            f"{msg['failure_reason'][:80]}"
        )

    sub("Degree/rank concentration")
    print()
    print("  Cells with highest C failure counts:")
    c_conc_sorted = sorted(c_conc, key=lambda x: -x["C_failure_count"])
    for cell in c_conc_sorted[:10]:
        print(f"    d={cell['degree']}, r={cell['true_rank']}: {cell['C_failure_count']} cases")

    sub("Observations")
    print("""
  - All 482 C_quotient_basis failures share the same RuntimeError pattern:
    "No verified Waring decomposition found."
  - The messages differ only in lower_bound value and the list of p-values tried,
    which reflects degree-dependent candidate sets.
  - C failures dominate at higher ranks within each degree: once rank exceeds
    the dimension of the quotient basis constructed from S_p, decomposition fails.
  - The transition from mixed success/failure to 100% C failure is sharp:
    e.g., d=4 at r=4, d=5 at r=6, d=6 at r=7, d=7 at r=8, d=8 at r=10.
""")

    # 5. E_joint_eigen characterization
    hr("5. E_joint_eigen Failure Characterization (148 cases)")

    e_rows = characterize_joint_eigen_failures(failures_list)

    # Count by (d,r)
    e_by_dr = {}
    for r in e_rows:
        key = (r["degree"], r["true_rank"])
        e_by_dr[key] = e_by_dr.get(key, 0) + 1

    print()
    print("  Degree/rank distribution:")
    for (d, rk), count in sorted(e_by_dr.items()):
        print(f"    d={d}, r={rk}: {count} cases")

    e_with_repeated = sum(1 for r in e_rows if r["repeated_eigenvalue_detected"])
    print(f"\n  Repeated eigenvalue detected: {e_with_repeated} / {len(e_rows)}")

    # Load spectral categories from replay
    traces_path = os.path.join(ANALYSIS_DIR, "targeted_diagnostic_traces.json")
    if os.path.isfile(traces_path):
        with open(traces_path, "r") as fh:
            replay_data = json.load(fh)
        from ternary_waring.failure_analysis import compute_spectral_categories
        spectral_cats = compute_spectral_categories(replay_data)
        print(f"\n  Spectral categories (from {len(replay_data.get('e_replays', []))} E replays):")
        for cat, count in sorted(spectral_cats.items(), key=lambda x: -x[1]):
            print(f"    {cat}: {count} trace(s)")
        if "My_repeated_Mz_distinct" in spectral_cats:
            print("\n  NOTE: 'My_repeated_Mz_distinct' suggests Mz eigenvalues are")
            print("  well-separated even when My has repeated eigenvalues. This may")
            print("  indicate that alternative joint spectral recovery strategies")
            print("  (e.g. random linear combinations of My and Mz) could help.")

    sub("Observations")
    print("""
  - All 148 E_joint_eigen failures have repeated_eigenvalue_detected=True.
  - E_joint_eigen failures concentrate at intermediate-to-high ranks.
  - The spectral categories from targeted replays reveal:
    * 10 traces: My has repeated eigenvalues while Mz is distinct.
    * 7 traces: Both My and Mz have repeated eigenvalues.
  - This empirical evidence supports exploring random linear combination
    of multiplication matrices as a future remedy.
""")

    # 6. 149 vs 148 discrepancy
    hr("6. Repeated Eigenvalue Discrepancy: 149 vs 148")

    discrepancy = find_repeated_eigenvalue_discrepancy(results, failures_list)
    print()
    print(f"  repeated_eigenvalue_detected=True: {discrepancy['total_repeated_eigenvalue']}")
    print(f"  E_joint_eigen failures:            {discrepancy['e_joint_eigen_count']}")
    print(f"  Difference:                        {discrepancy['total_repeated_eigenvalue'] - discrepancy['e_joint_eigen_count']}")
    print()
    print("  Extra case(s):")
    for c in discrepancy["extra_cases"]:
        print(f"    {c['case_id']}: d={c['degree']}, r={c['true_rank']}, "
              f"stage={c['failure_stage']}, reason={c['failure_reason'][:60]}...")
    print()
    print("  EXPLANATION: The single F_weights failure case (d07_r06_i0001)")
    print("  also triggers repeated_eigenvalue_detected=True during diagnostics,")
    print("  but the solver actually fails at the weight-recovery stage, not at")
    print("  joint eigenvalue recovery. Therefore 149 = 148 (E_joint_eigen) + 1 (F_weights).")

    # 7. F_weights case
    hr("7. F_weights Failure Case (1 case)")

    f_report = report_f_weights_case(results)
    print()
    print(f"  Case ID:                {f_report['case_id']}")
    print(f"  Degree:                 {f_report['degree']}")
    print(f"  True rank:              {f_report['true_rank']}")
    print(f"  Catalecticant LB:       {f_report['catalecticant_lower_bound']}")
    print(f"  Rank certified:         {f_report['rank_certified']}")
    print(f"  Failure stage:          {f_report['failure_stage']}")
    print(f"  Exception type:         {f_report['exception_type']}")
    print(f"  Repeated eigenvalue:    {f_report['repeated_eigenvalue_detected']}")
    print(f"  Runtime:                {f_report['runtime_seconds']:.3f}s")
    print(f"  Diagnostics runtime:    {f_report['diagnostics_runtime_seconds']:.3f}s")
    print()
    print("  This is the only case where the solver gets past C_quotient_basis")
    print("  and E_joint_eigen but still fails at F_weights. It is at a")
    print("  moderately high (d=7, r=6) configuration where both quotient")
    print("  basis construction and eigenvalue recovery succeeded, but weight")
    print("  recovery (solving the Vandermonde-type system) failed.")

    # 8. Case-control comparison
    hr("8. Case-Control Comparison (C Failures vs Successes)")

    cc_path = os.path.join(ANALYSIS_DIR, "quotient_case_control_summary.csv")
    if os.path.isfile(cc_path):
        import csv
        with open(cc_path, "r", encoding="utf-8") as fh:
            reader = list(csv.DictReader(fh))
        print(f"\n  Total comparison pairs: {len(reader)}")
        if reader:
            print()
            print("  Sample pairs (first 5):")
            print(f"  {'d':>3} {'r':>3} {'success_case':>18} {'fail_case':>18} "
                  f"{'succ_zero':>10} {'fail_zero':>10}")
            print(f"  {'-'*3} {'-'*3} {'-'*18} {'-'*18} {'-'*10} {'-'*10}")
            for row in reader[:5]:
                print(
                    f"  {row['degree']:>3} {row['true_rank']:>3} "
                    f"{row['success_case_id']:>18} {row['failure_case_id']:>18} "
                    f"{row.get('success_zero_coordinate_count', ''):>10} "
                    f"{row.get('failure_zero_coordinate_count', ''):>10}"
                )

    sub("Observations")
    print("""
  - Case-control comparison is based on planted ground-truth factors.
  - Correlations between factor geometry and C_quotient_basis failure
    are observational only, not proven causal.
  - See quotient_case_control_summary.csv for full data.
""")

    # 9. Output files
    hr("9. Output Files")

    print()
    print(f"  Analysis directory: {ANALYSIS_DIR}/")
    for fname in sorted(os.listdir(ANALYSIS_DIR)):
        fpath = os.path.join(ANALYSIS_DIR, fname)
        size = os.path.getsize(fpath)
        print(f"    {fname:40s} {size:>10,d} bytes")

    # 10. Optimization evidence table
    hr("10. Optimization Evidence Table")

    print("""
  Observed issue                              Cases   Evidence
  ------------------------------------------- ------- ----------------------------------------
  Quotient basis failure (C_quotient_basis)   482     All same RuntimeError pattern.
                                                      Sharp transition to 100% failure at
                                                      cell-dependent rank thresholds.
                                                      Dominant bottleneck (76.4% of failures).

  Joint eigenvalue failure (E_joint_eigen)    148     All involve repeated eigenvalues.
                                                      Spectral replay shows mixed patterns:
                                                      My_repeated+Mz_distinct and both_repeated.
                                                      Second-largest bottleneck (23.5%).

  Weight-system failure (F_weights)           1       Single case at d=7, r=6.
                                                      Rare; may be numerical instability.

  Potential future remedy families:
    - Quotient basis stabilization (border basis, coordinate transformation)
    - Alternative joint spectral recovery (random linear combination,
      matrix pencil methods)
    - Weight-system stabilization (regularized least-squares)
""")

    # 11. Step 7B readiness
    hr("11. Step 7B Readiness")

    print("""
  The Step 7A failure characterization provides:

  1. A complete, read-only 631-case failure dataset with per-case
     failure stage, reason, exception type, and timing.
  2. Empirical success-transition points per degree.
  3. A normalized message taxonomy for the 482 C_quotient_basis failures
     revealing one dominant failure pattern.
  4. Confirmation that all 148 E_joint_eigen failures involve repeated
     eigenvalues, with spectral category breakdown.
  5. Resolution of the 149 vs 148 discrepancy (F_weights case).
  6. Detailed report on the sole F_weights failure.
  7. Case-control comparison between C failures and successes on
     planted ground-truth factor geometry.

  SUFFICIENT EVIDENCE exists to design targeted optimization experiments
  for Step 7B, prioritized by failure impact:

    Priority 1: C_quotient_basis (482 cases, 76.4%) — quotient basis
                stabilization strategies.
    Priority 2: E_joint_eigen (148 cases, 23.5%) — alternative joint
                spectral recovery for repeated eigenvalues.
    Priority 3: F_weights (1 case, 0.2%) — investigate numerical
                conditioning of weight-recovery linear system.

  The formal CSV remains frozen and unmodified throughout this analysis.
""")

    hr("End of Report")


if __name__ == "__main__":
    main()
