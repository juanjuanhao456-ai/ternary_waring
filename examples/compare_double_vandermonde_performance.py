"""Compare two fixed Double Vandermonde performance benchmark runs."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Sequence


EXPECTED_CASE_COUNT = 5
EXPECTED_WORKERS = 1
EXPECTED_N_STARTS = 8
EXPECTED_RESIDUAL_TOL = 1e-8
RESIDUAL_REGRESSION_FACTOR = 100.0
RESIDUAL_REGRESSION_FLOOR_FACTOR = 0.1

_REQUIRED_FIELDS = {
    "case_id",
    "global_seed",
    "case_seed",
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
}
_CASE_IDENTITY_FIELDS = (
    "degree",
    "true_m",
    "true_n",
    "true_nnz",
    "max_m",
    "max_n",
    "global_seed",
    "case_seed",
)
_OUTPUT_FIELDS = (
    "case_id",
    "baseline_success",
    "candidate_success",
    "success_changed",
    "baseline_selected_m",
    "baseline_selected_n",
    "candidate_selected_m",
    "candidate_selected_n",
    "selected_grid_changed",
    "baseline_recovered_nnz",
    "candidate_recovered_nnz",
    "nnz_changed",
    "recovered_nnz_increased",
    "baseline_moment_residual",
    "candidate_moment_residual",
    "moment_residual_ratio",
    "moment_residual_regression",
    "baseline_polynomial_residual",
    "candidate_polynomial_residual",
    "polynomial_residual_ratio",
    "polynomial_residual_regression",
    "baseline_certified_optimal",
    "candidate_certified_optimal",
    "certified_optimal_changed",
    "baseline_runtime_seconds",
    "candidate_runtime_seconds",
    "speedup",
    "regression",
    "regression_reasons",
)


def _parse_bool(value: str, *, field: str, case_id: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{case_id}: {field} must be True or False, got {value!r}")


def _parse_optional_int(value: str, *, field: str, case_id: str) -> int | None:
    if value.strip() == "":
        return None
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{case_id}: invalid integer {field}={value!r}") from error


def _parse_optional_float(
    value: str, *, field: str, case_id: str
) -> float | None:
    if value.strip() == "":
        return None
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{case_id}: invalid float {field}={value!r}") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{case_id}: {field} must be finite, got {value!r}")
    return parsed


def _read_results_csv(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Performance results CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = sorted(_REQUIRED_FIELDS - set(reader.fieldnames))
        if missing:
            raise ValueError(f"CSV {path} is missing fields: {missing}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            case_id = row["case_id"]
            if not case_id:
                raise ValueError(f"CSV {path} contains an empty case_id")
            if case_id in rows:
                raise ValueError(f"CSV {path} contains duplicate case_id {case_id!r}")
            rows[case_id] = row
    if len(rows) != EXPECTED_CASE_COUNT:
        raise ValueError(
            f"CSV {path} contains {len(rows)} cases; "
            f"expected {EXPECTED_CASE_COUNT}"
        )
    return rows


def _read_summary(path: Path) -> dict[str, object]:
    summary_path = path.with_name("summary.json")
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Matching performance summary JSON not found: {summary_path}"
        )
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {summary_path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError(f"Summary {summary_path} has no config object")
    config = payload["config"]
    expected = {
        "case_count": EXPECTED_CASE_COUNT,
        "workers": EXPECTED_WORKERS,
        "n_starts": EXPECTED_N_STARTS,
        "residual_tol": EXPECTED_RESIDUAL_TOL,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(
                f"Summary {summary_path} has {field}={config.get(field)!r}; "
                f"expected {value!r}"
            )
    return payload


def _optional_ratio(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    if baseline == 0.0:
        return 1.0 if candidate == 0.0 else None
    return candidate / baseline


def _residual_regressed(
    baseline: float | None,
    candidate: float | None,
    *,
    residual_tol: float,
) -> bool:
    """Detect a tolerance violation or a material relative degradation."""
    if candidate is None:
        return baseline is not None
    if candidate > residual_tol:
        return True
    if baseline is None:
        return False
    material_floor = residual_tol * RESIDUAL_REGRESSION_FLOOR_FACTOR
    return bool(
        candidate > material_floor
        and candidate > baseline * RESIDUAL_REGRESSION_FACTOR
    )


def _case_value(row: dict[str, str], field: str) -> str | None:
    return row.get(field) if field in row else None


def _validate_case_identity(
    case_id: str,
    baseline: dict[str, str],
    candidate: dict[str, str],
) -> None:
    for field in _CASE_IDENTITY_FIELDS:
        baseline_value = _case_value(baseline, field)
        candidate_value = _case_value(candidate, field)
        if baseline_value != candidate_value:
            raise ValueError(
                f"{case_id}: benchmark identity field {field!r} differs: "
                f"baseline={baseline_value!r}, candidate={candidate_value!r}"
            )


def _compare_case(
    case_id: str,
    baseline: dict[str, str],
    candidate: dict[str, str],
) -> dict[str, object]:
    _validate_case_identity(case_id, baseline, candidate)
    baseline_success = _parse_bool(
        baseline["success"], field="success", case_id=case_id
    )
    candidate_success = _parse_bool(
        candidate["success"], field="success", case_id=case_id
    )
    baseline_certified = _parse_bool(
        baseline["certified_optimal"],
        field="certified_optimal",
        case_id=case_id,
    )
    candidate_certified = _parse_bool(
        candidate["certified_optimal"],
        field="certified_optimal",
        case_id=case_id,
    )

    integer_fields = ("selected_m", "selected_n", "recovered_nnz")
    baseline_integers = {
        field: _parse_optional_int(
            baseline[field], field=field, case_id=case_id
        )
        for field in integer_fields
    }
    candidate_integers = {
        field: _parse_optional_int(
            candidate[field], field=field, case_id=case_id
        )
        for field in integer_fields
    }
    baseline_moment = _parse_optional_float(
        baseline["moment_residual"], field="moment_residual", case_id=case_id
    )
    candidate_moment = _parse_optional_float(
        candidate["moment_residual"], field="moment_residual", case_id=case_id
    )
    baseline_polynomial = _parse_optional_float(
        baseline["polynomial_residual"],
        field="polynomial_residual",
        case_id=case_id,
    )
    candidate_polynomial = _parse_optional_float(
        candidate["polynomial_residual"],
        field="polynomial_residual",
        case_id=case_id,
    )
    baseline_runtime = _parse_optional_float(
        baseline["runtime_seconds"], field="runtime_seconds", case_id=case_id
    )
    candidate_runtime = _parse_optional_float(
        candidate["runtime_seconds"], field="runtime_seconds", case_id=case_id
    )
    if baseline_runtime is None or baseline_runtime <= 0:
        raise ValueError(f"{case_id}: baseline runtime must be positive")
    if candidate_runtime is None or candidate_runtime <= 0:
        raise ValueError(f"{case_id}: candidate runtime must be positive")

    grid_changed = (
        baseline_integers["selected_m"], baseline_integers["selected_n"]
    ) != (
        candidate_integers["selected_m"], candidate_integers["selected_n"]
    )
    nnz_changed = (
        baseline_integers["recovered_nnz"]
        != candidate_integers["recovered_nnz"]
    )
    nnz_increased = bool(
        baseline_integers["recovered_nnz"] is not None
        and (
            candidate_integers["recovered_nnz"] is None
            or candidate_integers["recovered_nnz"]
            > baseline_integers["recovered_nnz"]
        )
    )
    moment_regression = _residual_regressed(
        baseline_moment,
        candidate_moment,
        residual_tol=EXPECTED_RESIDUAL_TOL,
    )
    polynomial_regression = _residual_regressed(
        baseline_polynomial,
        candidate_polynomial,
        residual_tol=EXPECTED_RESIDUAL_TOL,
    )

    reasons = []
    if baseline_success and not candidate_success:
        reasons.append("success_true_to_false")
    if nnz_increased:
        reasons.append("recovered_nnz_increased")
    if baseline_certified and not candidate_certified:
        reasons.append("certified_optimal_true_to_false")
    if moment_regression:
        reasons.append("moment_residual_regression")
    if polynomial_regression:
        reasons.append("polynomial_residual_regression")

    return {
        "case_id": case_id,
        "baseline_success": baseline_success,
        "candidate_success": candidate_success,
        "success_changed": baseline_success != candidate_success,
        "baseline_selected_m": baseline_integers["selected_m"],
        "baseline_selected_n": baseline_integers["selected_n"],
        "candidate_selected_m": candidate_integers["selected_m"],
        "candidate_selected_n": candidate_integers["selected_n"],
        "selected_grid_changed": grid_changed,
        "baseline_recovered_nnz": baseline_integers["recovered_nnz"],
        "candidate_recovered_nnz": candidate_integers["recovered_nnz"],
        "nnz_changed": nnz_changed,
        "recovered_nnz_increased": nnz_increased,
        "baseline_moment_residual": baseline_moment,
        "candidate_moment_residual": candidate_moment,
        "moment_residual_ratio": _optional_ratio(
            candidate_moment, baseline_moment
        ),
        "moment_residual_regression": moment_regression,
        "baseline_polynomial_residual": baseline_polynomial,
        "candidate_polynomial_residual": candidate_polynomial,
        "polynomial_residual_ratio": _optional_ratio(
            candidate_polynomial, baseline_polynomial
        ),
        "polynomial_residual_regression": polynomial_regression,
        "baseline_certified_optimal": baseline_certified,
        "candidate_certified_optimal": candidate_certified,
        "certified_optimal_changed": baseline_certified != candidate_certified,
        "baseline_runtime_seconds": baseline_runtime,
        "candidate_runtime_seconds": candidate_runtime,
        "speedup": baseline_runtime / candidate_runtime,
        "regression": bool(reasons),
        "regression_reasons": reasons,
    }


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_OUTPUT_FIELDS)
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            serialized["regression_reasons"] = json.dumps(
                row["regression_reasons"], separators=(",", ":")
            )
            writer.writerow(serialized)


def _write_json(payload: dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare baseline and candidate fixed performance runs."
    )
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    baseline_path = args.baseline.resolve()
    candidate_path = args.candidate.resolve()
    output_dir = args.output_dir.resolve()

    baseline_rows = _read_results_csv(baseline_path)
    candidate_rows = _read_results_csv(candidate_path)
    baseline_summary = _read_summary(baseline_path)
    candidate_summary = _read_summary(candidate_path)
    baseline_ids = set(baseline_rows)
    candidate_ids = set(candidate_rows)
    if baseline_ids != candidate_ids:
        missing = sorted(baseline_ids - candidate_ids)
        unexpected = sorted(candidate_ids - baseline_ids)
        raise ValueError(
            "Baseline and candidate case_id sets differ: "
            f"missing_from_candidate={missing}, "
            f"unexpected_in_candidate={unexpected}"
        )

    rows = [
        _compare_case(case_id, baseline_rows[case_id], candidate_rows[case_id])
        for case_id in baseline_rows
    ]
    baseline_runtimes = [float(row["baseline_runtime_seconds"]) for row in rows]
    candidate_runtimes = [
        float(row["candidate_runtime_seconds"]) for row in rows
    ]
    speedups = [float(row["speedup"]) for row in rows]
    regression_cases = [row["case_id"] for row in rows if row["regression"]]
    summary = {
        "comparison": "double_vandermonde_performance_baseline_vs_candidate",
        "baseline_results_csv": str(baseline_path),
        "candidate_results_csv": str(candidate_path),
        "baseline_input_summary": baseline_summary,
        "candidate_input_summary": candidate_summary,
        "rules": {
            "residual_tol": EXPECTED_RESIDUAL_TOL,
            "residual_regression_factor": RESIDUAL_REGRESSION_FACTOR,
            "residual_material_floor": (
                EXPECTED_RESIDUAL_TOL * RESIDUAL_REGRESSION_FLOOR_FACTOR
            ),
            "regression_conditions": [
                "success changes from true to false",
                "recovered_nnz increases",
                "certified_optimal changes from true to false",
                "moment or polynomial residual exceeds tolerance",
                "moment or polynomial residual exceeds both the material "
                "floor and 100 times its baseline value",
            ],
        },
        "results": rows,
        "summary": {
            "case_count": len(rows),
            "baseline_median_runtime_seconds": statistics.median(
                baseline_runtimes
            ),
            "candidate_median_runtime_seconds": statistics.median(
                candidate_runtimes
            ),
            "median_speedup": statistics.median(speedups),
            "baseline_total_runtime_seconds": sum(baseline_runtimes),
            "candidate_total_runtime_seconds": sum(candidate_runtimes),
            "total_runtime_speedup": (
                sum(baseline_runtimes) / sum(candidate_runtimes)
            ),
            "success_change_count": sum(
                bool(row["success_changed"]) for row in rows
            ),
            "selected_grid_change_count": sum(
                bool(row["selected_grid_changed"]) for row in rows
            ),
            "nnz_change_count": sum(bool(row["nnz_changed"]) for row in rows),
            "certified_optimal_change_count": sum(
                bool(row["certified_optimal_changed"]) for row in rows
            ),
            "moment_residual_regression_count": sum(
                bool(row["moment_residual_regression"]) for row in rows
            ),
            "polynomial_residual_regression_count": sum(
                bool(row["polynomial_residual_regression"]) for row in rows
            ),
            "residual_significantly_worsened": any(
                row["moment_residual_regression"]
                or row["polynomial_residual_regression"]
                for row in rows
            ),
            "regression_case_count": len(regression_cases),
            "regression_case_ids": regression_cases,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    json_path = output_dir / "summary.json"
    _write_csv(rows, csv_path)
    _write_json(summary, json_path)

    aggregate = summary["summary"]
    print("Double Vandermonde performance comparison")
    print(
        f"baseline median runtime: "
        f"{aggregate['baseline_median_runtime_seconds']:.6f}s"
    )
    print(
        f"candidate median runtime: "
        f"{aggregate['candidate_median_runtime_seconds']:.6f}s"
    )
    print(f"median speedup: {aggregate['median_speedup']:.3f}x")
    print(f"total runtime speedup: {aggregate['total_runtime_speedup']:.3f}x")
    print(
        f"regressions: {aggregate['regression_case_count']}/{len(rows)}; "
        f"residual worsened={aggregate['residual_significantly_worsened']}"
    )
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    return 1 if regression_cases else 0


if __name__ == "__main__":
    raise SystemExit(main())
