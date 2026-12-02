"""Fixed pre-optimization performance baseline for Double Vandermonde.

The script deliberately contains no profiling or solver implementation.  It
selects five deterministic cases from existing benchmark manifests and runs
them serially through ``benchmark_double_vandermonde_case``.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ternary_waring.double_vandermonde_sparse.benchmark import (  # noqa: E402
    DoubleVandermondeBenchmarkCase,
    benchmark_double_vandermonde_case,
    generate_double_vandermonde_correctness_cases,
    generate_double_vandermonde_stability_cases,
    generate_double_vandermonde_stress_cases,
)


WORKERS = 1
N_STARTS = 8
RESIDUAL_TOL = 1e-8
OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "double_vandermonde" / "performance_baseline"
)
GUIDED_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "performance_catalecticant_guided"
)
ADAPTIVE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "performance_adaptive_multistart"
)
GUIDED_ADAPTIVE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "performance_catalecticant_guided_adaptive_multistart"
)

# label, manifest, global seed, case_id, max_m, max_n, expected metadata
# Expected metadata is (case_seed, degree, true_m, true_n, true_nnz).
_FIXED_CASE_SPECS = (
    (
        "small_2x2",
        "correctness",
        2027,
        "dv_d03_l_shape_i0000",
        2,
        2,
        (2259894230, 3, 2, 2, 3),
    ),
    (
        "medium_3x3",
        "stress",
        2028,
        "dv_stress_d05_m03_n03_k04_i0000",
        3,
        3,
        (2168956448, 5, 3, 3, 4),
    ),
    (
        "rectangular_3x4",
        "stress",
        2028,
        "dv_stress_d05_m03_n04_k05_i0001",
        3,
        4,
        (1665549835, 5, 3, 4, 5),
    ),
    (
        "large_4x4",
        "stress",
        2028,
        "dv_stress_d06_m04_n04_k06_i0002",
        4,
        4,
        (1040744546, 6, 4, 4, 6),
    ),
    (
        "closer_nodes_3x3",
        "stability",
        2030,
        "dv_stability_d06_fully_distinct_closer_nodes_i0004",
        3,
        3,
        (335842386, 6, 3, 3, 3),
    ),
)

_CSV_FIELDS = (
    "profile_label",
    "manifest",
    "global_seed",
    "case_seed",
    "case_id",
    "difficulty_class",
    "degree",
    "true_m",
    "true_n",
    "true_nnz",
    "max_m",
    "max_n",
    "selected_m",
    "selected_n",
    "recovered_nnz",
    "success",
    "moment_residual",
    "polynomial_residual",
    "certified_optimal",
    "runtime_seconds",
)


def _generate_manifest(
    name: str, global_seed: int
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate one existing deterministic manifest by name."""
    if name == "correctness":
        return generate_double_vandermonde_correctness_cases(global_seed)
    if name == "stress":
        return generate_double_vandermonde_stress_cases(global_seed)
    if name == "stability":
        return generate_double_vandermonde_stability_cases(global_seed)
    raise ValueError(f"Unknown benchmark manifest: {name}")


def fixed_performance_cases() -> list[
    tuple[str, str, DoubleVandermondeBenchmarkCase, int, int]
]:
    """Return the five fixed cases and their fixed search bounds."""
    manifests: dict[
        tuple[str, int], dict[str, DoubleVandermondeBenchmarkCase]
    ] = {}
    selected = []
    for (
        label,
        manifest_name,
        global_seed,
        case_id,
        max_m,
        max_n,
        expected_metadata,
    ) in _FIXED_CASE_SPECS:
        key = (manifest_name, global_seed)
        if key not in manifests:
            manifests[key] = {
                case.case_id: case
                for case in _generate_manifest(manifest_name, global_seed)
            }
        try:
            case = manifests[key][case_id]
        except KeyError as error:
            raise RuntimeError(
                f"Fixed case {case_id!r} is missing from the "
                f"{manifest_name!r} manifest."
            ) from error

        actual_metadata = (
            case.case_seed,
            case.degree,
            case.true_m,
            case.true_n,
            case.true_nnz,
        )
        if actual_metadata != expected_metadata:
            raise RuntimeError(
                f"Fixed case {case_id!r} metadata changed from "
                f"{expected_metadata} to {actual_metadata}."
            )
        selected.append((label, manifest_name, case, max_m, max_n))
    return selected


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(payload: dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the fixed serial Double Vandermonde performance cases."
    )
    parser.add_argument(
        "--catalecticant-guided-pruning",
        action="store_true",
        help=(
            "Pass the benchmark's precomputed Catalecticant lower bound into "
            "the opt-in auto-grid pruning path."
        ),
    )
    parser.add_argument(
        "--adaptive-multistart",
        action="store_true",
        help=(
            "Use opt-in 1->2->4->8 start checkpoints and stop only after "
            "a Catalecticant-certified candidate is available."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fixed serial baseline and write CSV plus JSON results."""
    args = _build_parser().parse_args(argv)
    if WORKERS != 1:
        raise RuntimeError("The fixed performance baseline must be serial.")

    cases = fixed_performance_cases()
    if args.catalecticant_guided_pruning and args.adaptive_multistart:
        output_dir = GUIDED_ADAPTIVE_OUTPUT_DIR
    elif args.catalecticant_guided_pruning:
        output_dir = GUIDED_OUTPUT_DIR
    elif args.adaptive_multistart:
        output_dir = ADAPTIVE_OUTPUT_DIR
    else:
        output_dir = OUTPUT_DIR
    rows: list[dict[str, object]] = []
    print("Double Vandermonde pre-optimization performance baseline")
    print(
        f"cases={len(cases)}, workers={WORKERS}, n_starts={N_STARTS}, "
        f"residual_tol={RESIDUAL_TOL:.1e}, "
        f"catalecticant_guided_pruning={args.catalecticant_guided_pruning}, "
        f"adaptive_multistart={args.adaptive_multistart}"
    )

    for index, (label, manifest_name, case, max_m, max_n) in enumerate(
        cases, start=1
    ):
        print(
            f"[{index}/{len(cases)}] {case.case_id}: degree={case.degree}, "
            f"true_grid={case.true_m}x{case.true_n}, "
            f"true_nnz={case.true_nnz}, case_seed={case.case_seed}"
        )
        result = benchmark_double_vandermonde_case(
            case,
            max_m=max_m,
            max_n=max_n,
            n_starts=N_STARTS,
            residual_tol=RESIDUAL_TOL,
            catalecticant_guided_pruning=(
                args.catalecticant_guided_pruning
            ),
            adaptive_multistart=args.adaptive_multistart,
        )
        row = {
            "profile_label": label,
            "manifest": manifest_name,
            "global_seed": case.global_seed,
            "case_seed": case.case_seed,
            "case_id": case.case_id,
            "difficulty_class": case.difficulty_class,
            "degree": case.degree,
            "true_m": case.true_m,
            "true_n": case.true_n,
            "true_nnz": case.true_nnz,
            "max_m": max_m,
            "max_n": max_n,
            "selected_m": result.selected_m,
            "selected_n": result.selected_n,
            "recovered_nnz": result.recovered_nnz,
            "success": result.success,
            "moment_residual": result.moment_residual,
            "polynomial_residual": result.polynomial_residual,
            "certified_optimal": result.certified_optimal,
            "runtime_seconds": result.runtime_seconds,
        }
        rows.append(row)
        print(
            f"    success={result.success}, "
            f"selected_grid={result.selected_m}x{result.selected_n}, "
            f"recovered_nnz={result.recovered_nnz}, "
            f"moment_residual={result.moment_residual!r}, "
            f"polynomial_residual={result.polynomial_residual!r}, "
            f"certified_optimal={result.certified_optimal}, "
            f"runtime_seconds={result.runtime_seconds:.6f}"
        )

    runtimes = [float(row["runtime_seconds"]) for row in rows]
    summary = {
        "benchmark": "double_vandermonde_pre_optimization_performance_baseline",
        "config": {
            "case_count": len(rows),
            "workers": WORKERS,
            "n_starts": N_STARTS,
            "residual_tol": RESIDUAL_TOL,
            "catalecticant_guided_pruning": (
                args.catalecticant_guided_pruning
            ),
            "adaptive_multistart": args.adaptive_multistart,
        },
        "results": rows,
        "summary": {
            "success_count": sum(bool(row["success"]) for row in rows),
            "total_runtime_seconds": sum(runtimes),
            "median_runtime_seconds": statistics.median(runtimes),
            "max_runtime_seconds": max(runtimes),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    json_path = output_dir / "summary.json"
    _write_csv(rows, csv_path)
    _write_json(summary, json_path)

    aggregate = summary["summary"]
    print("Summary")
    print(f"  success: {aggregate['success_count']}/{len(rows)}")
    print(f"  total runtime:  {aggregate['total_runtime_seconds']:.6f}s")
    print(f"  median runtime: {aggregate['median_runtime_seconds']:.6f}s")
    print(f"  max runtime:    {aggregate['max_runtime_seconds']:.6f}s")
    print(f"  CSV:  {csv_path}")
    print(f"  JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
