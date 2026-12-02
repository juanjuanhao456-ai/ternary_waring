"""Tests for real adaptive multi-start validation against saved full8 data."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ternary_waring.double_vandermonde_sparse.benchmark import (
    generate_double_vandermonde_comparison_cases,
)


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "validate_double_vandermonde_adaptive_multistart.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "validate_double_vandermonde_adaptive_multistart_test", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_reference(directory: Path, cases) -> Path:
    case_summaries = []
    details = []
    for index, case in enumerate(cases):
        selected_m = 1 + index
        selected_n = 1
        nnz = 2 + index
        success = index == 0
        certified = index == 0
        case_summaries.append(
            {
                "case_id": case.case_id,
                "benchmark_success": success,
                "benchmark_selected_m": selected_m,
                "benchmark_selected_n": selected_n,
                "benchmark_recovered_nnz": nnz,
                "full_auto_mn_certified": certified,
            }
        )
        details.append(
            {
                "case_id": case.case_id,
                "m": selected_m,
                "n": selected_n,
                "full_residual_norm": 1e-10 * (index + 1),
                "full_polynomial_residual": 1e-11 * (index + 1),
            }
        )

    summary = {
        "config": {
            "dataset": "ablation",
            "global_seed": 2033,
            "max_m": 3,
            "max_n": 3,
            "n_starts": 8,
            "residual_tol": 1e-8,
            "catalecticant_guided_pruning": True,
        },
        "auto_mn": {"cases": case_summaries},
    }
    summary_path = directory / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with (directory / "details.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    return summary_path


def test_real_validation_matches_references_and_honors_limit(
    tmp_path, monkeypatch
) -> None:
    module = _load_script()
    cases = generate_double_vandermonde_comparison_cases(global_seed=2033)[:3]
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    summary_path = _write_reference(reference_dir, cases)
    output_dir = tmp_path / "output"
    calls = []
    polynomial_to_case = {id(case.polynomial): case for case in cases}

    def fake_solver(poly, **kwargs):
        case = polynomial_to_case[id(poly)]
        index = cases.index(case)
        calls.append((case.case_id, dict(kwargs)))
        selected_m = 1 + index
        selected_n = 1
        nnz = 2 + index
        success = index == 0
        return SimpleNamespace(
            success=success,
            selected_m=selected_m,
            selected_n=selected_n,
            nnz=nnz,
            residual_norm=1e-10 * (index + 1),
            polynomial_residual=1e-11 * (index + 1),
            message="success" if success else "simulated failure",
            grid_history=[
                {
                    "m": selected_m,
                    "n": selected_n,
                    "evaluated": True,
                    "selected": True,
                    "requested_n_starts": 8,
                    "executed_n_starts": 4,
                    "early_stopped": True,
                    "early_stop_stage": 4,
                    "early_stop_reason": "certified_rank_lower_bound_reached",
                }
            ],
        )

    monkeypatch.setattr(
        module, "generate_double_vandermonde_comparison_cases", lambda **_: cases
    )
    monkeypatch.setattr(module, "solve_double_vandermonde_auto_mn", fake_solver)
    monkeypatch.setattr(
        module.benchmark_module,
        "_safe_catalecticant_rank_lower_bound",
        lambda poly: 2 if poly is cases[0].polynomial else 1,
    )

    assert module.main(
        [
            "--reference-summary",
            str(summary_path),
            "--output-dir",
            str(output_dir),
            "--limit",
            "2",
        ]
    ) == 0

    assert [case_id for case_id, _ in calls] == [
        cases[0].case_id,
        cases[1].case_id,
    ]
    assert all(kwargs["adaptive_multistart"] is True for _, kwargs in calls)
    assert all(
        kwargs["catalecticant_guided_pruning"] is True for _, kwargs in calls
    )
    assert all(kwargs["n_starts"] == 8 for _, kwargs in calls)

    with (output_dir / "results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert [row["case_id"] for row in rows] == [
        cases[0].case_id,
        cases[1].case_id,
    ]
    assert rows[0]["success_matches"] == "True"
    assert rows[0]["selected_grid_matches"] == "True"
    assert rows[0]["nnz_matches"] == "True"
    assert rows[0]["certified_status_matches"] == "True"
    assert rows[0]["adaptive_requested_starts_total"] == "8"
    assert rows[0]["adaptive_executed_starts_total"] == "4"

    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["case_count"] == 2
    assert summary["success_match_count"] == 2
    assert summary["selected_grid_match_count"] == 2
    assert summary["nnz_match_count"] == 2
    assert summary["certified_status_match_count"] == 2
    assert summary["adaptive_success_count"] == 1
    assert summary["adaptive_requested_starts_total"] == 16
    assert summary["adaptive_executed_starts_total"] == 8


def test_reference_matching_rejects_missing_case() -> None:
    module = _load_script()
    case = generate_double_vandermonde_comparison_cases(global_seed=2033)[0]
    with pytest.raises(ValueError, match="missing manifest case_id"):
        module.match_manifest_references([case], {})


def _validation_config(*, dataset_marker=True, **overrides):
    config = {
        "case_count": 60,
        "global_seed": 2033,
        "max_m": 3,
        "max_n": 3,
        "n_starts": 8,
        "residual_tol": 1e-8,
        "catalecticant_guided_pruning": True,
    }
    if dataset_marker:
        config["dataset"] = "ablation"
    config.update(overrides)
    return config


def _validate_config(module, config, reference_ids, manifest_ids):
    module._validate_reference_config(
        config,
        global_seed=2033,
        max_m=3,
        max_n=3,
        n_starts=8,
        residual_tol=1e-8,
        reference_case_ids=reference_ids,
        manifest_case_ids=manifest_ids,
    )


def test_new_reference_requires_matching_explicit_dataset() -> None:
    module = _load_script()
    _validate_config(module, _validation_config(), ("case",), ("case",))

    with pytest.raises(ValueError, match="dataset"):
        _validate_config(
            module,
            _validation_config(dataset="stability"),
            ("case",),
            ("case",),
        )


def test_legacy_reference_requires_exact_60_case_manifest() -> None:
    module = _load_script()
    manifest_ids = tuple(f"case-{index:02d}" for index in range(60))
    _validate_config(
        module,
        _validation_config(dataset_marker=False),
        tuple(reversed(manifest_ids)),
        manifest_ids,
    )

    mismatched_ids = (*manifest_ids[:-1], "different-case")
    with pytest.raises(ValueError, match="legacy case_id manifest"):
        _validate_config(
            module,
            _validation_config(dataset_marker=False),
            mismatched_ids,
            manifest_ids,
        )


def test_legacy_reference_still_rejects_other_config_mismatches() -> None:
    module = _load_script()
    manifest_ids = tuple(f"case-{index:02d}" for index in range(60))
    with pytest.raises(ValueError, match="max_m"):
        _validate_config(
            module,
            _validation_config(dataset_marker=False, max_m=4),
            manifest_ids,
            manifest_ids,
        )
