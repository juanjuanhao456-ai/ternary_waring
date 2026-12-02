"""Measure inactive-node opportunities in the fixed performance cases.

This script performs external runtime instrumentation only.  It temporarily
wraps ``update_bc_variable_projection`` and the module-local SciPy
``least_squares`` binding, forwards every call unchanged, and restores both
functions on exit.  No solver result or mathematical operation is modified.
"""

import argparse
import csv
import inspect
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import profile_double_vandermonde_performance as baseline
import ternary_waring.double_vandermonde_sparse.variable_projection as varpro


OUTPUT_DIR = (
    baseline.PROJECT_ROOT
    / "results"
    / "double_vandermonde"
    / "inactive_theta_diagnostic"
)

_UPDATE_FIELDS = (
    "update_index",
    "case_id",
    "profile_label",
    "manifest",
    "degree",
    "max_m",
    "max_n",
    "m",
    "n",
    "support_size",
    "active_b_count",
    "inactive_b_count",
    "active_c_count",
    "inactive_c_count",
    "original_theta_dim",
    "active_theta_dim",
    "inactive_theta_dim",
    "theta_reduction_fraction",
    "njev",
    "original_fd_residual_calls",
    "reduced_fd_residual_calls",
    "estimated_saved_fd_residual_calls",
    "optimizer_nfev",
    "optimizer_success",
    "final_residual_norm",
    "exception",
)


class _InactiveThetaInstrumentation:
    """Temporarily observe VarPro calls without changing their behavior."""

    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.case_context: dict[str, object] = {}
        self._current_record: dict[str, object] | None = None
        self._original_update = varpro.update_bc_variable_projection
        self._original_least_squares = varpro.least_squares
        self._update_signature = inspect.signature(self._original_update)

    def set_case(
        self,
        *,
        case_id: str,
        profile_label: str,
        manifest: str,
        degree: int,
        max_m: int,
        max_n: int,
    ) -> None:
        self.case_context = {
            "case_id": case_id,
            "profile_label": profile_label,
            "manifest": manifest,
            "degree": degree,
            "max_m": max_m,
            "max_n": max_n,
        }

    def clear_case(self) -> None:
        self.case_context = {}

    def _wrapped_least_squares(self, *args, **kwargs):
        result = self._original_least_squares(*args, **kwargs)
        if self._current_record is not None:
            njev = getattr(result, "njev", None)
            if njev is not None:
                self._current_record["_njev_values"].append(int(njev))
        return result

    def _wrapped_update(self, *args, **kwargs):
        bound = self._update_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        initial_b = bound.arguments["initial_b"]
        initial_c = bound.arguments["initial_c"]
        support = bound.arguments["support"]

        m = len(initial_b)
        n = len(initial_c)
        support_entries = tuple(support)
        active_b = {int(p) for p, _ in support_entries}
        active_c = {int(q) for _, q in support_entries}
        active_theta_dim = len(active_b) + len(active_c)
        original_theta_dim = m + n
        inactive_theta_dim = original_theta_dim - active_theta_dim

        record: dict[str, object] = {
            "update_index": len(self.records),
            **self.case_context,
            "m": m,
            "n": n,
            "support_size": len(support_entries),
            "active_b_count": len(active_b),
            "inactive_b_count": m - len(active_b),
            "active_c_count": len(active_c),
            "inactive_c_count": n - len(active_c),
            "original_theta_dim": original_theta_dim,
            "active_theta_dim": active_theta_dim,
            "inactive_theta_dim": inactive_theta_dim,
            "theta_reduction_fraction": (
                inactive_theta_dim / original_theta_dim
            ),
            "njev": None,
            "original_fd_residual_calls": None,
            "reduced_fd_residual_calls": None,
            "estimated_saved_fd_residual_calls": None,
            "optimizer_nfev": None,
            "optimizer_success": None,
            "final_residual_norm": None,
            "exception": None,
            "_njev_values": [],
        }

        previous_record = self._current_record
        self._current_record = record
        try:
            result = self._original_update(*args, **kwargs)
            record["optimizer_nfev"] = int(result.nfev)
            record["optimizer_success"] = bool(result.success)
            record["final_residual_norm"] = float(result.final_residual_norm)
            return result
        except Exception as error:
            record["exception"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            self._current_record = previous_record
            njev_values = record.pop("_njev_values")
            if njev_values:
                njev = sum(njev_values)
                record["njev"] = njev
                record["original_fd_residual_calls"] = original_theta_dim * njev
                record["reduced_fd_residual_calls"] = active_theta_dim * njev
                record["estimated_saved_fd_residual_calls"] = (
                    inactive_theta_dim * njev
                )
            self.records.append(record)

    def __enter__(self):
        varpro.update_bc_variable_projection = self._wrapped_update
        varpro.least_squares = self._wrapped_least_squares
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        varpro.update_bc_variable_projection = self._original_update
        varpro.least_squares = self._original_least_squares


def _summarize_records(records: list[dict[str, object]]) -> dict[str, object]:
    """Summarize one collection of observed VarPro updates."""
    total = len(records)
    inactive_count = sum(
        int(record["inactive_theta_dim"]) > 0 for record in records
    )
    reduction_fractions = [
        float(record["theta_reduction_fraction"]) for record in records
    ]
    dimension_counts = Counter(
        int(record["inactive_theta_dim"]) for record in records
    )
    dimension_distribution = {
        str(dimension): {
            "count": count,
            "fraction": count / total if total else 0.0,
        }
        for dimension, count in sorted(dimension_counts.items())
    }

    with_njev = [record for record in records if record["njev"] is not None]
    original_fd_calls = sum(
        int(record["original_fd_residual_calls"]) for record in with_njev
    )
    reduced_fd_calls = sum(
        int(record["reduced_fd_residual_calls"]) for record in with_njev
    )
    saved_fd_calls = sum(
        int(record["estimated_saved_fd_residual_calls"])
        for record in with_njev
    )

    return {
        "total_varpro_updates": total,
        "updates_with_inactive_nodes": inactive_count,
        "fraction_with_inactive_nodes": inactive_count / total if total else 0.0,
        "inactive_theta_dim_distribution": dimension_distribution,
        "mean_theta_reduction_fraction": (
            statistics.fmean(reduction_fractions)
            if reduction_fractions
            else 0.0
        ),
        "median_theta_reduction_fraction": (
            statistics.median(reduction_fractions)
            if reduction_fractions
            else 0.0
        ),
        "njev_available_updates": len(with_njev),
        "estimated_original_fd_residual_calls": original_fd_calls,
        "estimated_reduced_fd_residual_calls": reduced_fd_calls,
        "estimated_saved_fd_residual_calls": saved_fd_calls,
        "estimated_saved_fd_residual_call_fraction": (
            saved_fd_calls / original_fd_calls if original_fd_calls else 0.0
        ),
    }


def _group_summaries(
    records: list[dict[str, object]], key_function
) -> dict[str, dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        groups[str(key_function(record))].append(record)
    return {
        key: _summarize_records(group_records)
        for key, group_records in sorted(groups.items())
    }


def _write_csv(records: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_UPDATE_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def _write_json(payload: dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure inactive-node theta-reduction opportunities in the "
            "fixed Double Vandermonde performance cases."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--case",
        metavar="CASE_ID",
        help="Instrument exactly one fixed representative case.",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="Instrument all five fixed representative cases.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if baseline.WORKERS != 1:
        raise RuntimeError("Inactive-theta diagnostics must use workers=1.")

    fixed_cases = baseline.fixed_performance_cases()
    by_case_id = {entry[2].case_id: entry for entry in fixed_cases}
    if args.case is not None:
        try:
            selected = [by_case_id[args.case]]
        except KeyError as error:
            choices = ", ".join(by_case_id)
            raise SystemExit(
                f"Unknown fixed case_id {args.case!r}. Choose one of: {choices}"
            ) from error
    else:
        selected = fixed_cases

    case_results: list[dict[str, object]] = []
    instrumentation = _InactiveThetaInstrumentation()
    with instrumentation:
        for index, (label, manifest, case, max_m, max_n) in enumerate(
            selected, start=1
        ):
            print(
                f"[{index}/{len(selected)}] {case.case_id}: degree={case.degree}, "
                f"true_grid={case.true_m}x{case.true_n}, "
                f"search_grid={max_m}x{max_n}"
            )
            instrumentation.set_case(
                case_id=case.case_id,
                profile_label=label,
                manifest=manifest,
                degree=case.degree,
                max_m=max_m,
                max_n=max_n,
            )
            try:
                result = baseline.benchmark_double_vandermonde_case(
                    case,
                    max_m=max_m,
                    max_n=max_n,
                    n_starts=baseline.N_STARTS,
                    residual_tol=baseline.RESIDUAL_TOL,
                )
            finally:
                instrumentation.clear_case()
            case_results.append(
                {
                    "case_id": case.case_id,
                    "success": result.success,
                    "selected_m": result.selected_m,
                    "selected_n": result.selected_n,
                    "recovered_nnz": result.recovered_nnz,
                    "moment_residual": result.moment_residual,
                    "polynomial_residual": result.polynomial_residual,
                    "runtime_seconds": result.runtime_seconds,
                }
            )

    records = instrumentation.records
    summary = {
        "diagnostic": "double_vandermonde_inactive_theta_opportunities",
        "config": {
            "workers": baseline.WORKERS,
            "n_starts": baseline.N_STARTS,
            "residual_tol": baseline.RESIDUAL_TOL,
            "selected_case_ids": [entry[2].case_id for entry in selected],
        },
        "case_results": case_results,
        "overall": _summarize_records(records),
        "by_case": _group_summaries(records, lambda record: record["case_id"]),
        "by_grid": _group_summaries(
            records, lambda record: f"{record['m']}x{record['n']}"
        ),
        "by_support_size": _group_summaries(
            records, lambda record: record["support_size"]
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "updates.csv"
    json_path = OUTPUT_DIR / "summary.json"
    _write_csv(records, csv_path)
    _write_json(summary, json_path)

    overall = summary["overall"]
    print("Inactive-theta diagnostic summary")
    print(f"  total VarPro updates: {overall['total_varpro_updates']}")
    print(
        "  updates with inactive nodes: "
        f"{overall['updates_with_inactive_nodes']} "
        f"({overall['fraction_with_inactive_nodes']:.2%})"
    )
    print(
        "  estimated saved FD residual calls: "
        f"{overall['estimated_saved_fd_residual_calls']} "
        f"({overall['estimated_saved_fd_residual_call_fraction']:.2%})"
    )
    print(f"  CSV:  {csv_path}")
    print(f"  JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
