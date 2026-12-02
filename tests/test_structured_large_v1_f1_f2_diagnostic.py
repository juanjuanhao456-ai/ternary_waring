"""Fast tests for the structured-large-v1 F1/F2 failure diagnostic."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "diagnose_structured_large_v1_f1_f2_failures.py"
)


def _load_module():
    name = "diagnose_structured_large_v1_f1_f2_failures_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _result(module, case_id, test_name, *, success):
    return module.DiagnosticResult(
        case_id=case_id,
        test_name=test_name,
        max_m=1,
        max_n=4,
        n_starts=8,
        success=success,
        selected_m=1 if success else None,
        selected_n=4 if success else None,
        selected_grid_matches_planted=True if success else None,
        nnz=4,
        rank_lower_bound=4,
        moment_residual=1e-12 if success else 1e-4,
        polynomial_residual=1e-13 if success else 1e-5,
        runtime_seconds=0.1,
        evaluated_grid_count=1,
        capacity_skipped_grid_count=3,
        certified_skipped_grid_count=0,
        requested_starts_total=8,
        executed_starts_total=8,
        early_stopped_grid_count=0,
        selected_requested_n_starts=8,
        selected_executed_n_starts=8,
        selected_early_stopped=False,
        selected_early_stop_stage=None,
        selected_early_stop_reason=None,
        failure_reason=None if success else "failed",
    )


def test_all_four_official_cases_exist_with_exact_bounds() -> None:
    module = _load_module()
    cases = module.select_failure_cases()

    assert [case.case_id for case in cases] == list(module.FAILURE_CASE_IDS)
    assert len(cases) == 4
    assert [
        (case.profile_id, case.degree, case.search_max_m, case.search_max_n)
        for case in cases
    ] == [
        ("F1", 8, 1, 4),
        ("F2", 8, 4, 1),
        ("F1", 12, 1, 4),
        ("F2", 12, 4, 1),
    ]


def test_required_a_b_c_and_optional_d_parameters_are_exact() -> None:
    module = _load_module()
    for case in module.select_failure_cases():
        exact_m, exact_n = case.search_max_m, case.search_max_n
        assert module.required_test_specs(case) == (
            module.DiagnosticTestSpec("A_exact_8", exact_m, exact_n, 8),
            module.DiagnosticTestSpec("B_relaxed_4x4_8", 4, 4, 8),
            module.DiagnosticTestSpec("C_exact_16", exact_m, exact_n, 16),
        )
        assert module.optional_test_d_spec(case) == module.DiagnosticTestSpec(
            "D_exact_32", exact_m, exact_n, 32
        )


def test_exact_grid_initialization_prefixes_are_consistent() -> None:
    module = _load_module()
    for case in module.select_failure_cases():
        module.assert_initialization_prefix_consistency(case)


def test_d_runs_only_when_b_and_c_both_fail() -> None:
    module = _load_module()
    case_id = "case"

    assert module.should_run_test_d(
        [
            _result(module, case_id, "B_relaxed_4x4_8", success=False),
            _result(module, case_id, "C_exact_16", success=False),
        ]
    )
    for b_success, c_success in ((True, False), (False, True), (True, True)):
        assert not module.should_run_test_d(
            [
                _result(
                    module, case_id, "B_relaxed_4x4_8", success=b_success
                ),
                _result(module, case_id, "C_exact_16", success=c_success),
            ]
        )


def test_summary_classifies_all_rescue_outcomes() -> None:
    module = _load_module()
    outcomes = {
        "relaxed": (True, False, None, "relaxed_grid_rescued"),
        "starts16": (False, True, None, "more_starts_rescued"),
        "starts32": (False, False, True, "more_starts_rescued"),
        "both": (True, True, None, "both_rescued"),
        "neither": (False, False, False, "neither_rescued"),
    }

    for case_id, (b_success, c_success, d_success, expected) in outcomes.items():
        results = [
            _result(module, case_id, "A_exact_8", success=False),
            _result(
                module, case_id, "B_relaxed_4x4_8", success=b_success
            ),
            _result(module, case_id, "C_exact_16", success=c_success),
        ]
        if d_success is not None:
            results.append(
                _result(module, case_id, "D_exact_32", success=d_success)
            )
        assert module.classify_case_results(results) == expected

    cases = [SimpleNamespace(case_id="relaxed"), SimpleNamespace(case_id="neither")]
    combined = [
        _result(module, "relaxed", "A_exact_8", success=False),
        _result(module, "relaxed", "B_relaxed_4x4_8", success=True),
        _result(module, "relaxed", "C_exact_16", success=False),
        _result(module, "neither", "A_exact_8", success=False),
        _result(module, "neither", "B_relaxed_4x4_8", success=False),
        _result(module, "neither", "C_exact_16", success=False),
        _result(module, "neither", "D_exact_32", success=False),
    ]
    summary = module.summarize_results(cases, combined)
    assert summary["classifications"] == {
        "relaxed": "relaxed_grid_rescued",
        "neither": "neither_rescued",
    }
    assert summary["classification_counts"] == {
        "relaxed_grid_rescued": 1,
        "more_starts_rescued": 0,
        "both_rescued": 0,
        "neither_rescued": 1,
    }
