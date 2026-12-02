"""CLI for coordinate-transformation rescue experiment.

Subcommands:
    status    Print completion status from checkpoints (no solver runs).
    run       Run the full 482-case experiment with parallel workers.
    pilot     Run the 60-case pilot.
    materialize  Reconstruct summary CSVs from checkpoints.
    resume    Resume an interrupted run.

Run with:
    .\\venv\\Scripts\\python.exe examples\\run_coordinate_rescue.py status
    .\\venv\\Scripts\\python.exe examples\\run_coordinate_rescue.py pilot --workers=4
    .\\venv\\Scripts\\python.exe examples\\run_coordinate_rescue.py run --workers=8
    .\\venv\\Scripts\\python.exe examples\\run_coordinate_rescue.py resume --workers=16
    .\\venv\\Scripts\\python.exe examples\\run_coordinate_rescue.py materialize
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.benchmark_runner import read_benchmark_results_csv
from ternary_waring.coordinate_rescue_experiments import (
    DEFAULT_EXPECTED_C_FAILURE_COUNT,
    DEFAULT_FORMAL_RESULTS_PATH,
    TRANSFORM_MATRICES,
    build_experiment_fingerprint,
    compute_experiment_fingerprint,
    compute_rescue_status,
    materialize_checkpoints,
    run_coordinate_rescue_cases,
    select_pilot_c_cases,
    write_case_rescue_csv,
    write_transform_attempts_csv,
)

FORMAL_DIR = "results/formal_seed2027"
DEFAULT_OUTPUT_DIR = "results/quotient_coordinate_rescue_seed2027_clean"
GLOBAL_SEED = 2027
RESIDUAL_TOL = 1e-10


def get_c_failures():
    csv_path = os.path.join(FORMAL_DIR, "raw_results.csv")
    results = read_benchmark_results_csv(csv_path)
    return [
        r for r in results
        if not r.solver_success and r.failure_stage
        and "C_quotient" in r.failure_stage
    ]


def _formal_csv_path() -> str:
    return os.path.join(FORMAL_DIR, "raw_results.csv")


def _experiment_fingerprint(args, expected_case_count) -> str:
    return build_experiment_fingerprint(
        global_seed=GLOBAL_SEED,
        residual_tol=RESIDUAL_TOL,
        formal_results_path=_formal_csv_path(),
        expected_case_count=expected_case_count,
        case_timeout_seconds=args.case_timeout_seconds,
    )


def _print_configuration(args, cases, fingerprint):
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    checkpoint_count = 0
    if os.path.isdir(checkpoint_dir):
        checkpoint_count = len([
            name for name in os.listdir(checkpoint_dir) if name.endswith(".json")
        ])
    print(f"Input formal CSV:     {_formal_csv_path()}")
    print(f"Output directory:     {args.output_dir}")
    print(f"Checkpoint count:     {checkpoint_count}")
    resume_mode = "n/a" if not hasattr(args, "no_resume") else (not args.no_resume)
    worker_count = "n/a" if not hasattr(args, "workers") else args.workers
    print(f"Resume mode:          {resume_mode}")
    print(f"Transform fingerprint:{fingerprint}")
    print(f"Dataset fingerprint:  {fingerprint}")
    print(f"Residual tolerance:   {RESIDUAL_TOL:.1e}")
    print(f"Worker count:         {worker_count}")
    print(f"Case timeout:         {args.case_timeout_seconds}")
    print(f"C-failure cases:      {len(cases)}")


def cmd_status(args):
    """Print completion status."""
    cases = get_c_failures()
    fingerprint = _experiment_fingerprint(args, len(cases))
    status = compute_rescue_status(
        cases, args.output_dir, expected_fingerprint=fingerprint,
    )

    _print_configuration(args, cases, fingerprint)
    print(f"Experiment fingerprint: {compute_experiment_fingerprint()[:16]}...")
    print(f"Transform count: {len(TRANSFORM_MATRICES)}")
    print()
    print(f"Total C-failure cases: {status['total_cases']}")
    print(f"Completed:            {status['completed']}")
    print(f"  Rescued:            {status['completed_rescued']}")
    print(f"  Unrescued:          {status['completed_unrescued']}")
    print(f"  C-stage escaped:    {status['completed_c_stage_escaped']}")
    print(f"Remaining:            {status['remaining']}")
    print(f"Progress:             {status['pct_complete']:.1f}%")


def cmd_pilot(args):
    """Run 60-case pilot."""
    cases = get_c_failures()
    pilot_cases = select_pilot_c_cases(cases, pilot_count=60)

    fingerprint = _experiment_fingerprint(args, len(pilot_cases))
    _print_configuration(args, cases, fingerprint)
    print(f"Pilot: {len(pilot_cases)} cases, {args.workers} workers")
    run = run_coordinate_rescue_cases(
        pilot_cases,
        output_dir=args.output_dir,
        global_seed=GLOBAL_SEED,
        workers=args.workers,
        resume=not args.no_resume,
        residual_tol=RESIDUAL_TOL,
        formal_results_path=_formal_csv_path(),
        expected_case_count=len(pilot_cases),
        case_timeout_seconds=args.case_timeout_seconds,
    )
    results = run.completed_results

    # Write CSVs.
    write_case_rescue_csv(results, os.path.join(args.output_dir, "pilot_case_results.csv"))
    write_transform_attempts_csv(results, os.path.join(args.output_dir, "pilot_transform_attempts.csv"))

    rescued = sum(1 for r in results if r.rescued)
    escaped = sum(1 for r in results if r.c_stage_escaped)
    print(f"\nPilot complete: {rescued}/{len(results)} rescued ({rescued/len(results)*100:.1f}%)")
    print(f"C-stage escaped: {escaped}/{len(results)} ({escaped/len(results)*100:.1f}%)")
    if not run.is_complete:
        print(f"Pilot INCOMPLETE: timeouts={len(run.timed_out_results)}, worker_errors={len(run.worker_error_results)}")


def cmd_run(args):
    """Run full 482-case experiment."""
    cases = get_c_failures()
    if len(cases) != DEFAULT_EXPECTED_C_FAILURE_COUNT:
        raise RuntimeError(
            f"Expected {DEFAULT_EXPECTED_C_FAILURE_COUNT} C failures, got {len(cases)}"
        )
    fingerprint = _experiment_fingerprint(args, DEFAULT_EXPECTED_C_FAILURE_COUNT)
    _print_configuration(args, cases, fingerprint)
    print(f"Full run: {len(cases)} cases, {args.workers} workers")
    run = run_coordinate_rescue_cases(
        cases,
        output_dir=args.output_dir,
        global_seed=GLOBAL_SEED,
        workers=args.workers,
        resume=not args.no_resume,
        residual_tol=RESIDUAL_TOL,
        formal_results_path=_formal_csv_path(),
        expected_case_count=DEFAULT_EXPECTED_C_FAILURE_COUNT,
        case_timeout_seconds=args.case_timeout_seconds,
    )
    results = run.completed_results

    write_case_rescue_csv(results, os.path.join(args.output_dir, "quotient_coordinate_rescue_cases.csv"))
    write_transform_attempts_csv(results, os.path.join(args.output_dir, "coordinate_transform_attempts.csv"))

    rescued = sum(1 for r in results if r.rescued)
    escaped = sum(1 for r in results if r.c_stage_escaped)
    if not run.is_complete:
        print(f"\nFull experiment INCOMPLETE:")
        print(f"  Completed:        {len(results)}/{len(cases)}")
        print(f"  Timed out:        {len(run.timed_out_results)}")
        print(f"  Worker errors:    {len(run.worker_error_results)}")
        return

    print(f"\nFull experiment complete:")
    print(f"  Rescued:          {rescued}/{len(results)} ({rescued/len(results)*100:.1f}%)")
    print(f"  C-stage escaped:  {escaped}/{len(results)} ({escaped/len(results)*100:.1f}%)")
    print(f"  Downstream fails: {escaped - rescued}")


def cmd_resume(args):
    """Resume an interrupted run (same as run with resume=True)."""
    cmd_run(args)


def cmd_materialize(_args):
    """Reconstruct summary from checkpoints."""
    cases = get_c_failures()
    fingerprint = _experiment_fingerprint(_args, len(cases))
    summary = materialize_checkpoints(
        cases, _args.output_dir, expected_fingerprint=fingerprint,
    )

    if "error" in summary:
        print(f"Error: {summary['error']}")
        return

    print(json.dumps(summary, indent=2, default=str))

    # Also write CSVs from checkpoints.
    # Re-read all checkpoints into results.
    from ternary_waring.coordinate_rescue_experiments import (
        _checkpoint_dir, load_checkpoint, checkpoint_to_result,
    )
    ckpt_dir = _checkpoint_dir(_args.output_dir)
    results = []
    if os.path.isdir(ckpt_dir):
        for fname in sorted(os.listdir(ckpt_dir)):
            if fname.endswith(".json"):
                case_id = fname[:-5]
                ckpt = load_checkpoint(
                    _args.output_dir, case_id, expected_fingerprint=fingerprint,
                )
                if ckpt:
                    results.append(checkpoint_to_result(ckpt))

    if results:
        write_case_rescue_csv(results, os.path.join(_args.output_dir, "quotient_coordinate_rescue_cases.csv"))
        write_transform_attempts_csv(results, os.path.join(_args.output_dir, "coordinate_transform_attempts.csv"))
        print(f"\nMaterialized {len(results)} results to CSVs.")


def main():
    parser = argparse.ArgumentParser(
        description="Coordinate-transformation rescue experiment",
    )
    sub = parser.add_subparsers(dest="command")

    p_status = sub.add_parser("status", help="Print completion status")

    p_pilot = sub.add_parser("pilot", help="Run 60-case pilot")
    p_pilot.add_argument("--workers", type=int, default=4, help="Worker processes")
    p_pilot.add_argument("--no-resume", action="store_true", help="Don't skip completed cases")
    p_pilot.add_argument("--case-timeout-seconds", type=float, default=None)

    p_run = sub.add_parser("run", help="Run full 482-case experiment")
    p_run.add_argument("--workers", type=int, default=None, help="Worker processes (default: cpu_count)")
    p_run.add_argument("--no-resume", action="store_true", help="Don't skip completed cases")
    p_run.add_argument("--case-timeout-seconds", type=float, default=None)

    p_resume = sub.add_parser("resume", help="Resume interrupted run")
    p_resume.add_argument("--workers", type=int, default=None, help="Worker processes")
    p_resume.add_argument("--no-resume", action="store_true", help=argparse.SUPPRESS)
    p_resume.add_argument("--case-timeout-seconds", type=float, default=None)

    p_mat = sub.add_parser("materialize", help="Reconstruct CSVs from checkpoints")

    for subparser in (p_status, p_pilot, p_run, p_resume, p_mat):
        subparser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)

    p_status.add_argument("--case-timeout-seconds", type=float, default=None)
    p_mat.add_argument("--case-timeout-seconds", type=float, default=None)

    args = parser.parse_args()

    if args.command == "status":
        cmd_status(args)
    elif args.command == "pilot":
        cmd_pilot(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "resume":
        cmd_resume(args)
    elif args.command == "materialize":
        cmd_materialize(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
