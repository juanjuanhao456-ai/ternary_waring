"""Targeted tests for the G1 failure-only 32-start rescue diagnostic."""

import csv
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_general_waring_large_v1_failures_32starts.py"
)


def _load_module():
    name = "diagnose_general_waring_large_v1_failures_32starts_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_source(path, rows):
    fieldnames = (
        "case_id",
        "final_success",
        "recovered_nnz",
        "moment_residual",
        "polynomial_residual",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _case(case_id="case-a", *, degree=12, count=4, difficulty="closer_linear_forms"):
    return SimpleNamespace(
        case_id=case_id,
        degree=degree,
        planted_term_count=count,
        difficulty_class=difficulty,
        case_seed=12345,
        search_max_m=count,
        search_max_n=count,
        polynomial=object(),
    )


def _original(module, case_id="case-a", nnz=16):
    return module.OriginalFailure(case_id, nnz, 1e-3, 2e-3)


def _result(module, case_id, *, degree, count, difficulty, rescued):
    return module.RescueResult(
        case_id=case_id,
        degree=degree,
        planted_term_count=count,
        difficulty=difficulty,
        original_nnz=count * count,
        original_moment_residual=1e-3,
        original_polynomial_residual=2e-3,
        rescued=rescued,
        selected_m=count if rescued else None,
        selected_n=count if rescued else None,
        new_nnz=count if rescued else None,
        rank_lower_bound=count,
        new_moment_residual=1e-12 if rescued else None,
        new_polynomial_residual=1e-13 if rescued else None,
        runtime_seconds=1.0,
        failure_reason=None if rescued else "failed",
    )


def test_source_csv_strictly_selects_only_final_failures(tmp_path) -> None:
    module = _load_module()
    path = tmp_path / "results.csv"
    _write_source(
        path,
        [
            {
                "case_id": "case-a",
                "final_success": "True",
                "recovered_nnz": "2",
                "moment_residual": "1e-12",
                "polynomial_residual": "1e-13",
            },
            {
                "case_id": "case-b",
                "final_success": "False",
                "recovered_nnz": "4",
                "moment_residual": "1e-3",
                "polynomial_residual": "2e-3",
            },
            {
                "case_id": "case-c",
                "final_success": "false",
                "recovered_nnz": "9",
                "moment_residual": "3e-3",
                "polynomial_residual": "",
            },
        ],
    )
    case_ids, failures = module.read_original_failures(
        path, expected_total=3, expected_failures=2
    )
    assert case_ids == ["case-a", "case-b", "case-c"]
    assert [record.case_id for record in failures] == ["case-b", "case-c"]
    assert failures[1].original_polynomial_residual is None


def test_source_csv_rejects_wrong_failure_count_and_duplicates(tmp_path) -> None:
    module = _load_module()
    path = tmp_path / "results.csv"
    row = {
        "case_id": "case-a",
        "final_success": "False",
        "recovered_nnz": "4",
        "moment_residual": "1e-3",
        "polynomial_residual": "2e-3",
    }
    _write_source(path, [row, row])
    with pytest.raises(ValueError, match="Duplicate case_id"):
        module.read_original_failures(path, expected_total=2, expected_failures=2)

    _write_source(path, [row])
    with pytest.raises(ValueError, match="Expected 2 failed"):
        module.read_original_failures(path, expected_total=1, expected_failures=2)


def test_failure_ids_must_match_complete_official_manifest() -> None:
    module = _load_module()
    cases = [_case("case-a"), _case("case-b")]
    failures = [_original(module, "case-b")]
    matched = module.match_failures_to_manifest(
        ["case-b", "case-a"], failures, cases
    )
    assert [(record.case_id, case.case_id) for record, case in matched] == [
        ("case-b", "case-b")
    ]
    with pytest.raises(ValueError, match="does not match"):
        module.match_failures_to_manifest(["case-a", "unknown"], failures, cases)


def test_32_start_prefix_is_checked_for_every_search_grid(monkeypatch) -> None:
    module = _load_module()
    case = _case(count=2)
    calls = []

    def fake_generate(m, n, n_starts, seed, scale):
        calls.append((m, n, n_starts, seed, scale))
        return [
            (np.full(m, index, dtype=float), np.full(n, -index, dtype=float))
            for index in range(n_starts)
        ]

    monkeypatch.setattr(module, "generate_initial_bc", fake_generate)
    module.assert_32_start_prefix_consistency(case)
    assert calls == [
        (m, n, starts, case.case_seed, 1.0)
        for m in (1, 2)
        for n in (1, 2)
        for starts in (16, 32)
    ]


def test_rescue_uses_exact_case_and_frozen_32_start_configuration(monkeypatch) -> None:
    module = _load_module()
    case = _case()
    original = _original(module)
    prefix_checks = []
    captured = {}
    monkeypatch.setattr(
        module,
        "assert_32_start_prefix_consistency",
        lambda active_case: prefix_checks.append(active_case),
    )
    monkeypatch.setattr(
        module,
        "catalecticant_rank_lower_bound",
        lambda poly: (4, {"poly": poly}),
    )

    def fake_solver(poly, max_m, max_n, **kwargs):
        captured.update({"poly": poly, "max_m": max_m, "max_n": max_n, **kwargs})
        return SimpleNamespace(
            success=True,
            selected_m=4,
            selected_n=4,
            nnz=4,
            residual_norm=1e-12,
            polynomial_residual=2e-13,
        )

    monkeypatch.setattr(module, "solve_double_vandermonde_auto_mn", fake_solver)
    result = module.run_rescue_case(original, case)
    assert prefix_checks == [case]
    assert captured == {
        "poly": case.polynomial,
        "max_m": case.search_max_m,
        "max_n": case.search_max_n,
        "n_starts": 32,
        "seed": case.case_seed,
        "init_scale": 1.0,
        "residual_tol": 1e-8,
        "rank_lower_bound": 4,
        "catalecticant_guided_pruning": True,
        "adaptive_multistart": True,
        "optimizer_gtol": 1e-12,
    }
    assert result.rescued is True
    assert result.new_nnz == 4
    assert result.original_nnz == original.original_nnz


def test_summary_reports_rescue_breakdowns() -> None:
    module = _load_module()
    records = [
        _result(
            module,
            "a",
            degree=12,
            count=4,
            difficulty="closer_linear_forms",
            rescued=True,
        ),
        _result(
            module,
            "b",
            degree=12,
            count=3,
            difficulty="normal",
            rescued=False,
        ),
        _result(
            module,
            "c",
            degree=15,
            count=4,
            difficulty="closer_linear_forms",
            rescued=True,
        ),
    ]
    summary = module.summarize_rescues(records)
    assert summary["total_failures"] == 3
    assert summary["rescued_count"] == 2
    assert summary["remaining_failure_count"] == 1
    assert summary["rescued_by_degree"]["12"]["rescued_count"] == 1
    assert summary["rescued_by_degree"]["15"]["rescued_count"] == 1
    assert summary["rescued_by_r"]["4"]["rescued_count"] == 2
    assert summary["rescued_by_difficulty"]["closer_linear_forms"][
        "rescued_count"
    ] == 2
    assert summary["n_starts"] == 32
    assert summary["optimizer_gtol"] == 1e-12


def test_workers_default_to_one_and_reject_nonpositive_values() -> None:
    module = _load_module()
    assert module._build_parser().parse_args([]).workers == 1
    with pytest.raises(SystemExit):
        module._build_parser().parse_args(["--workers", "0"])


def test_serial_runner_preserves_current_case_order(monkeypatch) -> None:
    module = _load_module()
    cases = [_case("case-a", count=2), _case("case-b", count=3)]
    selected = [(_original(module, case.case_id), case) for case in cases]
    calls = []

    def fake_run(original, case):
        calls.append((original.case_id, case.case_id))
        return _result(
            module,
            case.case_id,
            degree=case.degree,
            count=case.planted_term_count,
            difficulty=case.difficulty_class,
            rescued=True,
        )

    monkeypatch.setattr(module, "run_rescue_case", fake_run)
    results = module.run_rescue_cases(selected, workers=1)
    assert calls == [("case-a", "case-a"), ("case-b", "case-b")]
    assert [result.case_id for result in results] == ["case-a", "case-b"]


def test_parallel_runner_submits_one_case_per_task_and_restores_order(
    monkeypatch,
) -> None:
    module = _load_module()
    cases = [
        _case("case-a", count=2),
        _case("case-b", count=3),
        _case("case-c", count=4),
    ]
    selected = [(_original(module, case.case_id), case) for case in cases]
    executed = []
    executor_instances = []

    def fake_run(original, case):
        executed.append((original.case_id, case.case_id))
        return _result(
            module,
            case.case_id,
            degree=case.degree,
            count=case.planted_term_count,
            difficulty=case.difficulty_class,
            rescued=True,
        )

    class FakeFuture:
        def __init__(self, result):
            self._result = result

        def result(self):
            return self._result

    class FakeExecutor:
        def __init__(self, max_workers):
            self.max_workers = max_workers
            self.submissions = []
            executor_instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def submit(self, function, original, case):
            self.submissions.append((function, original, case))
            return FakeFuture(function(original, case))

    monkeypatch.setattr(module, "run_rescue_case", fake_run)
    results = module.run_rescue_cases(
        selected,
        workers=2,
        executor_factory=FakeExecutor,
        completion_iterator=lambda futures: reversed(list(futures)),
    )

    executor = executor_instances[0]
    assert executor.max_workers == 2
    assert len(executor.submissions) == len(cases)
    assert all(
        submission[0] is fake_run for submission in executor.submissions
    )
    assert sorted(executed) == [
        ("case-a", "case-a"),
        ("case-b", "case-b"),
        ("case-c", "case-c"),
    ]
    assert [result.case_id for result in results] == [
        "case-a",
        "case-b",
        "case-c",
    ]
