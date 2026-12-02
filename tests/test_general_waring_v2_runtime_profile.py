"""Targeted tests for the general-Waring-v2 runtime diagnostic."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "profile_general_waring_v2_runtime.py"
)


def _load_module():
    name = "profile_general_waring_v2_runtime_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _history(count, *, success_at=None, nnz=3):
    return [
        {
            "initialization_index": index,
            "success": success_at is not None and index >= success_at,
            "nnz": nnz,
        }
        for index in range(count)
    ]


def _grid_profile(module, *, selected, executed, runtime=1.0, category=None):
    early = executed < 16
    stop_category = category or (f"certified_at_{executed}" if early else "full_budget_never_success")
    return module.GeneralWaringV2GridProfile(
        case_id="case",
        degree=12,
        difficulty_class="normal",
        m=2,
        n=2,
        selected=selected,
        requested_n_starts=16,
        executed_n_starts=executed,
        early_stopped=early,
        early_stop_stage=executed if early else None,
        early_stop_reason="certified_rank_lower_bound_reached" if early else None,
        success=early,
        best_nnz=3 if early else 4,
        best_residual=1e-12 if early else 1e-3,
        rank_lower_bound=3,
        certified=early,
        grid_runtime_seconds=runtime,
        stop_category=stop_category,
        success_within_first_8=early,
        certified_within_first_8=early,
        continued_after_success_at_8=False,
        extra_starts_after_8=max(executed - 8, 0),
    )


def test_checkpoint_schedule_is_one_two_four_eight_sixteen() -> None:
    module = _load_module()
    assert module.expected_checkpoints(16) == (1, 2, 4, 8, 16)
    assert module.CHECKPOINTS == (1, 2, 4, 8, 16)


@pytest.mark.parametrize("stage", (1, 2, 4, 8))
def test_early_stop_categories(stage) -> None:
    module = _load_module()
    assert module.classify_grid_stop(
        requested_n_starts=16,
        executed_n_starts=stage,
        early_stopped=True,
        early_stop_stage=stage,
        success=True,
        best_nnz=3,
        rank_lower_bound=3,
    ) == f"certified_at_{stage}"


@pytest.mark.parametrize(
    ("success", "nnz", "lower_bound", "expected"),
    (
        (False, 9, 3, "full_budget_never_success"),
        (True, 4, 3, "full_budget_success_but_nnz_above_lower_bound"),
        (True, 3, None, "full_budget_lower_bound_unavailable"),
        (True, 3, 3, "certified_at_16"),
        (True, 2, 3, "full_budget_other"),
    ),
)
def test_full_budget_reason_categories(success, nnz, lower_bound, expected) -> None:
    module = _load_module()
    assert module.classify_grid_stop(
        requested_n_starts=16,
        executed_n_starts=16,
        early_stopped=False,
        early_stop_stage=None,
        success=success,
        best_nnz=nnz,
        rank_lower_bound=lower_bound,
    ) == expected


def test_first_eight_success_and_certificate_flags() -> None:
    module = _load_module()
    success, certified = module._history_flags(
        _history(16, success_at=5, nnz=4), rank_lower_bound=3
    )
    assert success is True
    assert certified is False

    success, certified = module._history_flags(
        _history(8, success_at=7, nnz=3), rank_lower_bound=3
    )
    assert success is True
    assert certified is True


def test_certified_within_eight_cannot_execute_all_sixteen() -> None:
    module = _load_module()
    case = module.generate_general_waring_pilot_cases()[0]
    result = SimpleNamespace(
        requested_n_starts=16,
        executed_n_starts=16,
        history=_history(16, success_at=7, nnz=1),
        early_stopped=False,
        early_stop_stage=None,
        early_stop_reason=None,
        success=True,
        nnz=1,
        residual_norm=1e-12,
    )
    capture = module.GridCallCapture(1, 1, 0.1, result)
    with pytest.raises(RuntimeError, match="certified within the first eight"):
        module.build_grid_profile(
            case,
            capture,
            {"selected": True},
            rank_lower_bound=1,
        )


def test_grid_profile_records_extra_starts_after_success() -> None:
    module = _load_module()
    case = module.generate_general_waring_pilot_cases()[3]
    result = SimpleNamespace(
        requested_n_starts=16,
        executed_n_starts=16,
        history=_history(16, success_at=3, nnz=4),
        early_stopped=False,
        early_stop_stage=None,
        early_stop_reason=None,
        success=True,
        nnz=4,
        residual_norm=1e-10,
    )
    profile = module.build_grid_profile(
        case,
        module.GridCallCapture(3, 3, 2.0, result),
        {"selected": False},
        rank_lower_bound=3,
    )
    assert profile.requested_n_starts == 16
    assert profile.executed_n_starts == 16
    assert profile.success_within_first_8 is True
    assert profile.certified_within_first_8 is False
    assert profile.continued_after_success_at_8 is True
    assert profile.extra_starts_after_8 == 8
    assert profile.stop_category == "full_budget_success_but_nnz_above_lower_bound"


def test_selected_and_non_selected_summary_are_separate() -> None:
    module = _load_module()
    grids = [
        _grid_profile(module, selected=True, executed=4, runtime=1.0),
        _grid_profile(
            module,
            selected=False,
            executed=16,
            runtime=3.0,
            category="full_budget_never_success",
        ),
    ]
    cases = [
        module.GeneralWaringV2CaseProfile(
            case_id="case",
            degree=12,
            planted_term_count=3,
            difficulty_class="normal",
            success=True,
            selected_m=2,
            selected_n=2,
            recovered_nnz=3,
            rank_lower_bound=3,
            certified_optimal=True,
            case_runtime_seconds=4.0,
            evaluated_grid_count=2,
            capacity_skipped_grid_count=0,
            certificate_skipped_grid_count=0,
            total_requested_starts=32,
            total_executed_starts=20,
            early_stopped_grid_count=1,
            full_16_grid_count=1,
        )
    ]
    summary = module.summarize_profiles(cases, grids)
    assert summary["total_requested_starts"] == 32
    assert summary["total_executed_starts"] == 20
    assert summary["executed_start_saving_fraction"] == pytest.approx(12 / 32)
    assert summary["extra_starts_after_8"] == 8
    assert summary["extra_starts_fraction"] == pytest.approx(8 / 20)
    assert summary["by_selected_status"]["selected"]["executed_starts"] == 4
    assert summary["by_selected_status"]["non_selected"]["executed_starts"] == 16
    assert summary["by_selected_status"]["non_selected"]["total_runtime_seconds"] == 3.0


def test_capture_wrapper_preserves_call_and_restores_original(monkeypatch) -> None:
    module = _load_module()
    sentinel = object()
    received = []

    def fake_auto_init(*args, **kwargs):
        received.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(
        module.mn_search_module,
        "solve_double_vandermonde_polynomial_auto_init",
        fake_auto_init,
    )
    with module.capture_fixed_grid_calls() as captures:
        returned = module.mn_search_module.solve_double_vandermonde_polynomial_auto_init(
            "poly", m=2, n=3, marker="unchanged"
        )
    assert returned is sentinel
    assert received == [(("poly",), {"m": 2, "n": 3, "marker": "unchanged"})]
    assert len(captures) == 1
    assert (captures[0].m, captures[0].n) == (2, 3)
    assert captures[0].result is sentinel
    assert (
        module.mn_search_module.solve_double_vandermonde_polynomial_auto_init
        is fake_auto_init
    )
