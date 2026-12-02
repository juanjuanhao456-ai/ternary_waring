"""Fast tests for the offline adaptive multi-start diagnostic."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "profile_double_vandermonde_adaptive_multistart.py"
)


def _load_module():
    name = "profile_double_vandermonde_adaptive_multistart_test"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _entry(index, *, success, nnz, residual, support=((0, 0),)):
    return {
        "initialization_index": index,
        "success": success,
        "nnz": nnz,
        "residual_norm": residual,
        "polynomial_residual": residual / 10,
        "support": support,
    }


def _case(module):
    return SimpleNamespace(
        case_id="case",
        structure_class="random_sparse",
        difficulty_class="normal",
        degree=5,
        global_seed=2033,
        case_seed=17,
    )


def _capture(module, history, best_index):
    best = history[best_index]
    return module._CapturedFixedGridCall(
        case_id="case",
        m=2,
        n=2,
        requested_n_starts=len(history),
        history=history,
        solver_success=best["success"],
        solver_nnz=best["nnz"],
        solver_residual_norm=best["residual_norm"],
        solver_polynomial_residual=best["polynomial_residual"],
        solver_support=best["support"],
        solver_best_initialization_index=best_index,
    )


def test_adaptive_stages_are_disjoint_prefixes() -> None:
    module = _load_module()

    assert module.adaptive_stage_checkpoints(8) == (1, 2, 4, 8)
    stages = module.adaptive_stage_new_indices(8)
    assert stages == ((0,), (1,), (2, 3), (4, 5, 6, 7))
    flattened = [index for stage in stages for index in stage]
    assert flattened == list(range(8))
    assert len(flattened) == len(set(flattened))


def test_earliest_certified_stage_and_prefix_selection_rule() -> None:
    module = _load_module()
    history = [
        _entry(0, success=True, nnz=3, residual=1e-12),
        _entry(1, success=True, nnz=2, residual=5e-9, support=((0, 0), (1, 1))),
        _entry(2, success=True, nnz=2, residual=1e-12, support=((0, 1), (1, 0))),
        _entry(3, success=False, nnz=1, residual=1e-3),
        _entry(4, success=True, nnz=2, residual=1e-13),
        _entry(5, success=False, nnz=4, residual=1e-2),
        _entry(6, success=True, nnz=3, residual=1e-14),
        _entry(7, success=False, nnz=4, residual=1.0),
    ]

    prefix = module.select_history_prefix(history, 2)
    assert prefix["initialization_index"] == 1
    row = module.simulate_fixed_grid_adaptive(
        _capture(module, history, best_index=4),
        rank_lower_bound=2,
        case=_case(module),
    )

    assert row["earliest_certified_stage"] == 2
    assert row["adaptive_simulated_starts"] == 2
    assert row["saved_starts"] == 6
    assert row["adaptive_best_initialization_index"] == 1
    assert row["full_best_initialization_index"] == 4
    assert row["nnz_matches"] is True
    assert row["best_initialization_index_matches"] is False


def test_never_certified_executes_all_starts_and_full_selection_matches() -> None:
    module = _load_module()
    history = [
        _entry(index, success=True, nnz=3, residual=1e-5 / (index + 1))
        for index in range(8)
    ]
    capture = _capture(module, history, best_index=7)

    row = module.simulate_fixed_grid_adaptive(
        capture,
        rank_lower_bound=2,
        case=_case(module),
    )

    assert row["earliest_certified_stage"] == "never"
    assert row["adaptive_simulated_starts"] == 8
    assert row["saved_starts"] == 0
    assert row["adaptive_best_initialization_index"] == 7
    assert row["full_history_selection_matches_solver"] is True
    assert row["success_matches"] is True
    assert row["support_matches"] is True


def test_failed_prefix_selection_uses_minimum_residual() -> None:
    module = _load_module()
    history = [
        _entry(0, success=False, nnz=4, residual=1e-2),
        _entry(1, success=False, nnz=4, residual=1e-4),
        _entry(2, success=False, nnz=4, residual=1e-3),
    ]

    selected = module.select_history_prefix(history, 3)

    assert selected["initialization_index"] == 1


def test_auto_mn_simulation_uses_existing_selection_key() -> None:
    module = _load_module()
    rows = [
        {
            "m": 1,
            "n": 3,
            "full_success": True,
            "full_nnz": 3,
            "full_residual_norm": 1e-12,
            "adaptive_success": True,
            "adaptive_nnz": 3,
            "adaptive_residual_norm": 1e-12,
        },
        {
            "m": 2,
            "n": 2,
            "full_success": True,
            "full_nnz": 2,
            "full_residual_norm": 1e-8,
            "adaptive_success": True,
            "adaptive_nnz": 2,
            "adaptive_residual_norm": 1e-8,
        },
        {
            "m": 1,
            "n": 4,
            "full_success": True,
            "full_nnz": 2,
            "full_residual_norm": 1e-10,
            "adaptive_success": True,
            "adaptive_nnz": 2,
            "adaptive_residual_norm": 1e-10,
        },
        {
            "m": 4,
            "n": 1,
            "full_success": True,
            "full_nnz": 2,
            "full_residual_norm": 1e-11,
            "adaptive_success": True,
            "adaptive_nnz": 2,
            "adaptive_residual_norm": 1e-11,
        },
    ]

    full = module.select_auto_mn_candidate(rows, adaptive=False)
    adaptive = module.select_auto_mn_candidate(rows, adaptive=True)

    assert (full["m"], full["n"]) == (2, 2)
    assert adaptive is full


def test_dataset_selection_uses_existing_generators(monkeypatch) -> None:
    module = _load_module()
    ablation_cases = [SimpleNamespace(difficulty_class="normal")]
    stability_cases = [SimpleNamespace(difficulty_class="closer_nodes")]
    calls = []

    def comparison_generator(seed):
        calls.append(("ablation", seed))
        return ablation_cases

    def stability_generator(seed):
        calls.append(("stability", seed))
        return stability_cases

    monkeypatch.setattr(
        module, "generate_double_vandermonde_comparison_cases", comparison_generator
    )
    monkeypatch.setattr(
        module, "generate_double_vandermonde_stability_cases", stability_generator
    )

    selected_ablation, ablation_seed = module.select_diagnostic_cases(
        "ablation", global_seed=41
    )
    selected_stability, stability_seed = module.select_diagnostic_cases(
        "stability", global_seed=42
    )

    assert selected_ablation is ablation_cases
    assert selected_stability is stability_cases
    assert (ablation_seed, stability_seed) == (41, 42)
    assert calls == [("ablation", 41), ("stability", 42)]


def test_difficulty_filter_selects_only_matching_cases(monkeypatch) -> None:
    module = _load_module()
    normal = SimpleNamespace(difficulty_class="normal")
    closer = SimpleNamespace(difficulty_class="closer_nodes")
    imbalance = SimpleNamespace(difficulty_class="weight_imbalance")
    monkeypatch.setattr(
        module,
        "generate_double_vandermonde_stability_cases",
        lambda seed: [normal, closer, imbalance, closer],
    )

    selected, resolved_seed = module.select_diagnostic_cases(
        "stability", difficulty="closer_nodes"
    )

    assert selected == [closer, closer]
    assert resolved_seed == 2030


def test_default_dataset_preserves_ablation_manifest_and_seed(monkeypatch) -> None:
    module = _load_module()
    expected = [SimpleNamespace(difficulty_class="normal")]
    calls = []

    def comparison_generator(seed):
        calls.append(seed)
        return expected

    monkeypatch.setattr(
        module, "generate_double_vandermonde_comparison_cases", comparison_generator
    )

    selected, resolved_seed = module.select_diagnostic_cases()

    assert selected is expected
    assert resolved_seed == 2033
    assert calls == [2033]
