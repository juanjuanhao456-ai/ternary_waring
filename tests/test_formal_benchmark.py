"""Tests for formal benchmark infrastructure."""

import os
import tempfile

import pytest

from ternary_waring.formal_benchmark import (
    FORMAL_CELLS,
    RUNTIME_STRESS_CELLS,
    FormalBenchmarkConfig,
    generate_experiment_manifest,
    write_experiment_manifest_json,
    generate_formal_manifest,
    run_formal_benchmark,
    validate_formal_results,
    write_formal_manifest_csv,
)


# ---------------------------------------------------------------------------
# Frozen grid
# ---------------------------------------------------------------------------

def test_formal_cells_count() -> None:
    assert len(FORMAL_CELLS) == 45


def test_formal_cells_unique() -> None:
    assert len(set(FORMAL_CELLS)) == len(FORMAL_CELLS)


def test_formal_cells_increasing_degree() -> None:
    """Cells are ordered by degree, then rank."""
    for i in range(1, len(FORMAL_CELLS)):
        d1, r1 = FORMAL_CELLS[i - 1]
        d2, r2 = FORMAL_CELLS[i]
        assert (d1 < d2) or (d1 == d2 and r1 <= r2)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_config_expected_total() -> None:
    config = FormalBenchmarkConfig()
    assert config.expected_total_cases == 45 * 25
    assert config.expected_total_cases == 1125


def test_config_hold_out_seed() -> None:
    config = FormalBenchmarkConfig()
    assert config.global_seed == 2027
    assert config.require_certified is False


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def test_manifest_count() -> None:
    config = FormalBenchmarkConfig()
    manifest = generate_formal_manifest(config)
    assert len(manifest) == 1125


def test_manifest_unique_ids() -> None:
    config = FormalBenchmarkConfig()
    manifest = generate_formal_manifest(config)
    ids = [m["case_id"] for m in manifest]
    assert len(ids) == len(set(ids))


def test_manifest_25_per_cell() -> None:
    config = FormalBenchmarkConfig()
    manifest = generate_formal_manifest(config)
    cell_counts: dict[str, int] = {}
    for m in manifest:
        key = f"({m['degree']},{m['true_rank']})"
        cell_counts[key] = cell_counts.get(key, 0) + 1
    for count in cell_counts.values():
        assert count == 25


def test_manifest_csv() -> None:
    config = FormalBenchmarkConfig()
    manifest = generate_formal_manifest(config)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        tmp = f.name
    try:
        write_formal_manifest_csv(manifest, tmp)
        assert os.path.isfile(tmp)
    finally:
        os.unlink(tmp)


# ---------------------------------------------------------------------------
# Formal runner (tiny dry run)
# ---------------------------------------------------------------------------

def test_formal_runner_tiny() -> None:
    config = FormalBenchmarkConfig(
        experiment_name="test_tiny",
        global_seed=2027,
        cells=[(3, 1), (3, 2)],
        samples_per_cell=2,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_formal_benchmark(config, tmpdir)
        assert len(results) == 4  # 2 cells * 2 samples
        # Check manifest was written.
        assert os.path.isfile(os.path.join(tmpdir, "case_manifest.csv"))
        # Check raw CSV.
        assert os.path.isfile(os.path.join(tmpdir, "raw_results.csv"))


def test_formal_runner_resume() -> None:
    """Second run of the same config skips all cases."""
    config = FormalBenchmarkConfig(
        experiment_name="test_resume",
        global_seed=2027,
        cells=[(3, 1)],
        samples_per_cell=3,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        # First run.
        r1 = run_formal_benchmark(config, tmpdir)
        assert len(r1) == 3

        # Second run -- should skip all.
        r2 = run_formal_benchmark(config, tmpdir)
        assert len(r2) == 3
        # Verify same case_ids.
        assert [r.case_id for r in r1] == [r.case_id for r in r2]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_validate_complete() -> None:
    config = FormalBenchmarkConfig(
        cells=[(3, 1)], samples_per_cell=2, global_seed=2027,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_formal_benchmark(config, tmpdir)
        report = validate_formal_results(results, config)
        assert report["complete"] is True
        assert report["total"] == 2
        assert len(report["issues"]) == 0


def test_validate_duplicate_detected() -> None:
    config = FormalBenchmarkConfig(
        cells=[(3, 1)], samples_per_cell=2, global_seed=2027,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_formal_benchmark(config, tmpdir)
        # Duplicate the first result.
        results.append(results[0])
        report = validate_formal_results(results, config)
        assert report["complete"] is False
        assert report["duplicates"] >= 1


def test_validate_missing_detected() -> None:
    config = FormalBenchmarkConfig(
        cells=[(3, 1)], samples_per_cell=3, global_seed=2027,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_formal_benchmark(config, tmpdir)
        # Drop one result.
        report = validate_formal_results(results[:-1], config)
        assert report["complete"] is False
        assert report["missing"] >= 1


def test_validate_unexpected_detected() -> None:
    config = FormalBenchmarkConfig(
        cells=[(3, 1)], samples_per_cell=1, global_seed=2027,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_formal_benchmark(config, tmpdir)
        # Add result for different degree.
        from ternary_waring.benchmark_runner import LargeBenchmarkResult
        extra = LargeBenchmarkResult(
            case_id="d99_r99_i0000", seed=0, degree=99, true_rank=99,
            catalecticant_lower_bound=0, rank_certified=False,
        )
        results.append(extra)
        report = validate_formal_results(results, config)
        assert report["complete"] is False
        assert report["unexpected"] >= 1



# ---------------------------------------------------------------------------
# New tests for Step 6A.1
# ---------------------------------------------------------------------------

def test_runtime_stress_cells() -> None:
    assert len(RUNTIME_STRESS_CELLS) == 2
    assert (8, 11) in RUNTIME_STRESS_CELLS
    assert (8, 12) in RUNTIME_STRESS_CELLS
    # Runtime stress cells must NOT be in FORMAL_CELLS.
    for cell in RUNTIME_STRESS_CELLS:
        assert cell not in FORMAL_CELLS


def test_d3r3_not_filtered() -> None:
    """(3,3) must be in FORMAL_CELLS (was wrongly filtered before)."""
    assert (3, 3) in FORMAL_CELLS


def test_d3r3_solver_succeeds() -> None:
    """Known d=3, r=3 case: solve_waring should succeed."""
    from ternary_waring import generate_waring_polynomial, solve_waring
    poly = generate_waring_polynomial(
        3, [1, 2, 3], [(1, 1, 1), (1, 2, 0), (0, 1, 1)],
    )
    result = solve_waring(poly)
    assert result.rank == 3
    assert result.residual < 1e-10


def test_total_formal_cases() -> None:
    config = FormalBenchmarkConfig()
    assert config.expected_total_cases == len(FORMAL_CELLS) * 25


def test_experiment_manifest() -> None:
    config = FormalBenchmarkConfig()
    manifest = generate_experiment_manifest(config)
    assert manifest["experiment_name"] == "formal_baseline_seed2027"
    assert manifest["formal_seed"] == 2027
    assert manifest["pilot_design_seed"] == 2026
    assert manifest["samples_per_cell"] == 25
    assert len(manifest["formal_cells"]) == 45
    assert manifest["expected_total_cases"] == 1125
    assert manifest["require_certified"] is False
    assert manifest["solver_api"] == "solve_waring"


def test_experiment_manifest_json() -> None:
    config = FormalBenchmarkConfig()
    manifest = generate_experiment_manifest(config)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        tmp = f.name
    try:
        write_experiment_manifest_json(manifest, tmp)
        import json
        with open(tmp) as fh:
            loaded = json.load(fh)
        assert loaded["experiment_name"] == config.experiment_name
        assert "timestamp" in loaded
    finally:
        os.unlink(tmp)


def test_assert_git_clean() -> None:
    """Sanity: function should not raise during test (may be dirty)."""
    from ternary_waring.formal_benchmark import assert_git_clean_for_formal_run
    # Just verify it executes without crashing.
    try:
        assert_git_clean_for_formal_run()
    except RuntimeError:
        pass  # Expected if working tree is dirty.

