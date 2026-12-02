"""Pilot benchmark for rank-grid design (Step 5).

Two-stage experiment:
  Stage A: generation + Catalecticant certification scan
  Stage B: solver pilot on selected cells

Run the tiny pilot first for validation; then the full pilot.

Usage:
    python examples/run_pilot_benchmark.py          # full pilot
    python examples/run_pilot_benchmark.py --tiny   # tiny validation
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.benchmark_runner import (
    PilotConfig,
    default_pilot_config,
    generate_pilot_grid_recommendation,
    run_stage_a_certification_scan,
    run_stage_b_solver_pilot,
    analyze_benchmark_results,
    summarize_synthetic_benchmark,
    write_analysis_summary_csv,
    write_benchmark_results_csv,
    write_pilot_recommendation_csv,
    write_stage_a_csv,
)


def run_pilot(config: PilotConfig, results_dir: str, label: str) -> None:
    """Execute both stages of the pilot and write all outputs."""
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print(f"Pilot Benchmark -- {label}")
    print("=" * 70)
    print(f"  seed      = {config.global_seed}")
    print(f"  degrees   = {config.degrees}")
    print(f"  gen/cell  = {config.generation_samples_per_cell}")
    print(f"  solv/cell = {config.solver_samples_per_cell}")
    print(f"  strong_th = {config.cert_strong_threshold}")
    print(f"  poor_th   = {config.cert_poor_threshold}")
    print(f"  output    = {os.path.abspath(results_dir)}")
    print()

    # ---- Stage A -------------------------------------------------------
    print("--- Stage A: Certification Scan ---")
    stage_a = run_stage_a_certification_scan(config)

    stage_a_path = os.path.join(results_dir, "stage_a_certification_scan.csv")
    write_stage_a_csv(stage_a, stage_a_path)
    print(f"  Wrote: {stage_a_path}")

    # Summarize Stage A.
    strong = [r for r in stage_a if r["candidate_status"] == "strong_candidate"]
    borderline = [r for r in stage_a if r["candidate_status"] == "borderline"]
    poor = [r for r in stage_a if r["candidate_status"] == "poor_certification"]
    print(f"  Cells: {len(stage_a)} total")
    print(f"    strong_candidate:    {len(strong)}")
    print(f"    borderline:          {len(borderline)}")
    print(f"    poor_certification:  {len(poor)}")
    print()

    # ---- Stage B -------------------------------------------------------
    print("--- Stage B: Solver Pilot ---")
    stage_b = run_stage_b_solver_pilot(config, stage_a, results_dir)

    raw_csv = os.path.join(results_dir, "raw_solver_results.csv")
    if stage_b:
        write_benchmark_results_csv(stage_b, raw_csv)

    solver_summary = summarize_synthetic_benchmark(stage_b) if stage_b else {}
    print(f"  Cases run:  {len(stage_b)}")
    print(f"  Successes:  {solver_summary.get('solver_successes', 0)}")
    print(f"  Failures:   {solver_summary.get('solver_failures', 0)}")
    print()

    # ---- Analysis ------------------------------------------------------
    if stage_b:
        analysis_paths = write_analysis_summary_csv(
            analyze_benchmark_results(stage_b), results_dir,
        ) if stage_b else {}
    else:
        analysis_paths = {}
    print("--- Summary CSVs ---")
    for name, p in analysis_paths.items():
        print(f"  {name}: {p}")

    # ---- Recommendation ------------------------------------------------
    recs = generate_pilot_grid_recommendation(stage_a, stage_b)
    rec_path = os.path.join(results_dir, "pilot_grid_recommendation.csv")
    write_pilot_recommendation_csv(recs, rec_path)
    print(f"  recommendation: {rec_path}")

    include = [r for r in recs if r["recommendation"] == "include"]
    low = [r for r in recs if r["recommendation"] == "include_low_samples"]
    excl = [r for r in recs if r["recommendation"].startswith("exclude")]
    print(f"  Recommended cells:")
    print(f"    include:             {len(include)}")
    print(f"    include_low_samples: {len(low)}")
    print(f"    exclude:             {len(excl)}")

    # Print failure taxonomy.
    ft = solver_summary.get("failure_taxonomy", {})
    if ft.get("total_failures", 0) > 0:
        print()
        print("--- Failure Taxonomy ---")
        for stage, count in sorted(ft.get("counts", {}).items(), key=lambda x: -x[1]):
            print(f"  {stage}: {count}")


def main() -> None:
    tiny = "--tiny" in sys.argv

    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results",
        "pilot_tiny" if tiny else "pilot_seed2026",
    )

    if tiny:
        config = PilotConfig(
            global_seed=2026,
            degrees=[3, 4],
            ranks_by_degree={3: [1, 2], 4: [1, 2, 3]},
            generation_samples_per_cell=2,
            solver_samples_per_cell=2,
            stage_b_include_borderline=False,
        )
    else:
        config = default_pilot_config()

    run_pilot(config, results_dir, "Tiny Pilot" if tiny else "Full Pilot")


if __name__ == "__main__":
    main()

