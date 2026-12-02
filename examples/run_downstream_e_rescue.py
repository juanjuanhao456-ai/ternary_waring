"""CLI for downstream E_joint_eigen reuse on C-coordinate-rescue checkpoints.

Subcommands:
    status        Print completion status from checkpoints (no solver runs).
    run           Run the downstream-E reuse over escaped-but-unrescued cases.
    materialize   Reconstruct summary CSVs from checkpoints.

Run with:
    .\\venv\\Scripts\\python.exe examples\\run_downstream_e_rescue.py status
    .\\venv\\Scripts\\python.exe examples\\run_downstream_e_rescue.py run --workers=16
    .\\venv\\Scripts\\python.exe examples\\run_downstream_e_rescue.py materialize
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ternary_waring.downstream_e_rescue import (
    DEFAULT_GLOBAL_SEED,
    DEFAULT_RESIDUAL_TOL,
    DEFAULT_SOURCE_DIR,
    build_downstream_e_fingerprint,
    compute_downstream_e_status,
    load_downstream_e_checkpoint,
    materialize_downstream_e_results,
    run_downstream_e_rescue_cases,
    select_downstream_cases,
    write_downstream_e_attempts_csv,
    write_downstream_e_case_csv,
)


def _default_output_dir(source_dir: str) -> str:
    return os.path.join(source_dir, "downstream_e_rescue")


def _expected_fingerprint(args, cases):
    return build_downstream_e_fingerprint(
        source_dir=args.source_dir,
        expected_case_count=len(cases),
        residual_tol=args.residual_tol,
        case_timeout_seconds=args.case_timeout_seconds,
    )


def _print_configuration(args, cases, fingerprint):
    output_dir = _default_output_dir(args.source_dir) if args.output_dir is None else args.output_dir
    checkpoint_count = 0
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    if os.path.isdir(checkpoint_dir):
        checkpoint_count = len([
            name for name in os.listdir(checkpoint_dir) if name.endswith(".json")
        ])
    print(f"Source directory:      {args.source_dir}")
    print(f"Output directory:      {output_dir}")
    print(f"Checkpoint count:      {checkpoint_count}")
    resume_mode = "n/a" if not hasattr(args, "no_resume") else (not args.no_resume)
    worker_count = "n/a" if not hasattr(args, "workers") else args.workers
    print(f"Resume mode:           {resume_mode}")
    print(f"E-stage only:          {not args.include_all_downstream}")
    print(f"Experiment fingerprint:{fingerprint[:16]}...")
    print(f"Residual tolerance:    {args.residual_tol:.1e}")
    print(f"Worker count:          {worker_count}")
    print(f"Case timeout:          {args.case_timeout_seconds}")
    print(f"Selected cases:        {len(cases)}")


def cmd_status(args):
    """Print completion status (no solver runs)."""
    cases = select_downstream_cases(
        args.source_dir, e_stage_only=not args.include_all_downstream)
    output_dir = _default_output_dir(args.source_dir) if args.output_dir is None else args.output_dir
    fingerprint = _expected_fingerprint(args, cases)
    status = compute_downstream_e_status(
        args.source_dir,
        output_dir,
        e_stage_only=not args.include_all_downstream,
        expected_fingerprint=fingerprint,
    )
    _print_configuration(args, cases, fingerprint)
    print()
    print(f"Total selected:        {status['total_cases']}")
    print(f"Completed:             {status['completed']}")
    print(f"  Rescued:             {status['completed_rescued']}")
    print(f"Remaining:             {status['remaining']}")
    print(f"Progress:              {status['pct_complete']:.1f}%")


def cmd_run(args):
    """Run the downstream-E reuse experiment."""
    cases = select_downstream_cases(
        args.source_dir, e_stage_only=not args.include_all_downstream)
    output_dir = _default_output_dir(args.source_dir) if args.output_dir is None else args.output_dir
    fingerprint = _expected_fingerprint(args, cases)
    _print_configuration(args, cases, fingerprint)

    run = run_downstream_e_rescue_cases(
        cases,
        source_dir=args.source_dir,
        output_dir=output_dir,
        global_seed=args.global_seed,
        workers=args.workers,
        resume=not args.no_resume,
        residual_tol=args.residual_tol,
        case_timeout_seconds=args.case_timeout_seconds,
    )
    results = run.completed_results

    write_downstream_e_case_csv(
        results, os.path.join(output_dir, "downstream_e_rescue_cases.csv"))
    write_downstream_e_attempts_csv(
        results, os.path.join(output_dir, "downstream_e_strategy_attempts.csv"))

    rescued = sum(1 for r in results if r.rescued)
    if not run.is_complete:
        print(f"\nDownstream-E reuse INCOMPLETE:")
        print(f"  Completed:        {len(results)}/{len(cases)}")
        print(f"  Timed out:        {len(run.timed_out_results)}")
        print(f"  Worker errors:    {len(run.worker_error_results)}")
        return

    print(f"\nDownstream-E reuse complete:")
    print(f"  Rescued:          {rescued}/{len(results)} "
          f"({rescued / len(results) * 100:.1f}%)")


def cmd_materialize(args):
    """Reconstruct summary CSVs from checkpoints."""
    cases = select_downstream_cases(
        args.source_dir, e_stage_only=not args.include_all_downstream)
    output_dir = _default_output_dir(args.source_dir) if args.output_dir is None else args.output_dir
    fingerprint = _expected_fingerprint(args, cases)
    summary = materialize_downstream_e_results(
        args.source_dir,
        output_dir,
        e_stage_only=not args.include_all_downstream,
        expected_fingerprint=fingerprint,
    )
    print(f"Total selected:     {summary['total_cases']}")
    print(f"Materialized:       {summary['materialized']}")
    print(f"Rescued:            {summary['rescued']}")
    print(f"Rescue rate:        {summary['pct_rescued']:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Downstream E_joint_eigen reuse on C-coordinate-rescue checkpoints",
    )
    sub = parser.add_subparsers(dest="command")

    p_status = sub.add_parser("status", help="Print completion status")
    p_run = sub.add_parser("run", help="Run the downstream-E reuse experiment")
    p_mat = sub.add_parser("materialize", help="Reconstruct CSVs from checkpoints")

    for subparser in (p_status, p_run, p_mat):
        subparser.add_argument(
            "--source-dir", default=DEFAULT_SOURCE_DIR,
            help="Directory holding C-coordinate-rescue checkpoints")
        subparser.add_argument(
            "--output-dir", default=None,
            help="Output directory (default: <source-dir>/downstream_e_rescue)")
        subparser.add_argument(
            "--case-timeout-seconds", type=float, default=None)
        subparser.add_argument(
            "--include-all-downstream", action="store_true",
            help="Also attempt non-E downstream failures")

    p_run.add_argument("--workers", type=int, default=None,
                       help="Worker threads (default: cpu_count)")
    p_run.add_argument("--no-resume", action="store_true",
                       help="Do not skip completed cases")
    p_run.add_argument("--global-seed", type=int, default=DEFAULT_GLOBAL_SEED)
    p_run.add_argument("--residual-tol", type=float, default=DEFAULT_RESIDUAL_TOL)

    p_status.add_argument("--residual-tol", type=float, default=DEFAULT_RESIDUAL_TOL)
    p_mat.add_argument("--residual-tol", type=float, default=DEFAULT_RESIDUAL_TOL)

    args = parser.parse_args()

    if args.command == "status":
        cmd_status(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "materialize":
        cmd_materialize(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
