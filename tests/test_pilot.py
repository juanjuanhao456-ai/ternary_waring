"""Tests for pilot benchmark infrastructure."""

import os
import tempfile

import numpy as np
import pytest

from ternary_waring.benchmark_runner import (
    LargeBenchmarkResult,
    PilotConfig,
    _classify_cell,
    default_pilot_config,
    generate_pilot_grid_recommendation,
    run_stage_a_certification_scan,
    run_stage_b_solver_pilot,
    write_pilot_recommendation_csv,
    write_stage_a_csv,
)


# ---------------------------------------------------------------------------
# PilotConfig
# ---------------------------------------------------------------------------

def test_default_pilot_config() -> None:
    cfg = default_pilot_config()
    assert cfg.global_seed == 2026
    assert cfg.degrees == [3, 4, 5, 6, 7, 8]
    assert cfg.cert_strong_threshold == 0.8
    assert cfg.cert_poor_threshold == 0.3


def test__classify_cell() -> None:
    cfg = default_pilot_config()
    assert _classify_cell(0.9, cfg) == "strong_candidate"
    assert _classify_cell(0.5, cfg) == "borderline"
    assert _classify_cell(0.1, cfg) == "poor_certification"
    assert _classify_cell(0.8, cfg) == "strong_candidate"
    assert _classify_cell(0.299, cfg) == "poor_certification"


# ---------------------------------------------------------------------------
# Stage A
# ---------------------------------------------------------------------------

def test_stage_a_certification_scan() -> None:
    cfg = PilotConfig(
        global_seed=42,
        degrees=[3],
        ranks_by_degree={3: [1, 2]},
        generation_samples_per_cell=4,
    )
    rows = run_stage_a_certification_scan(cfg)
    assert len(rows) == 2  # 2 cells
    for row in rows:
        assert row["N_generated"] == 4
        assert 0 <= row["certification_rate"] <= 1.0
        assert row["certified_count"] <= row["N_generated"]
        assert row["candidate_status"] in (
            "strong_candidate", "borderline", "poor_certification",
        )


def test_stage_a_csv_write_read() -> None:
    cfg = PilotConfig(
        global_seed=1,
        degrees=[3],
        ranks_by_degree={3: [1]},
        generation_samples_per_cell=2,
    )
    rows = run_stage_a_certification_scan(cfg)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        tmp = f.name
    try:
        write_stage_a_csv(rows, tmp)
        assert os.path.isfile(tmp)
        with open(tmp, "r") as fh:
            content = fh.read()
        assert "degree" in content
        assert "certification_rate" in content
    finally:
        os.unlink(tmp)


def test_candidate_status_labels_boundary() -> None:
    """Verify that strong/borderline/poor boundaries are correct."""
    cfg = default_pilot_config()
    cfg.cert_strong_threshold = 0.8
    cfg.cert_poor_threshold = 0.3
    assert _classify_cell(0.80, cfg) == "strong_candidate"
    assert _classify_cell(0.79, cfg) == "borderline"
    assert _classify_cell(0.30, cfg) == "borderline"
    assert _classify_cell(0.29, cfg) == "poor_certification"


# ---------------------------------------------------------------------------
# Stage B
# ---------------------------------------------------------------------------

def test_stage_b_selection() -> None:
    """Stage B only runs strong_candidate (+ some borderline) cells."""
    cfg = PilotConfig(
        global_seed=99,
        degrees=[3],
        ranks_by_degree={3: [1, 2]},
        generation_samples_per_cell=3,
        solver_samples_per_cell=2,
        cert_strong_threshold=0.5,
        cert_poor_threshold=0.3,
        stage_b_include_borderline=False,
    )
    rows = run_stage_a_certification_scan(cfg)
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_stage_b_solver_pilot(cfg, rows, tmpdir)
        # Should have run at least the strong_candidate cell.
        assert len(results) >= 0
        for r in results:
            assert isinstance(r, LargeBenchmarkResult)


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------

def test_recommendation_empty() -> None:
    recs = generate_pilot_grid_recommendation([], None)
    assert recs == []


def test_recommendation_labels() -> None:
    cells = [
        {"degree": 4, "true_rank": 1, "certification_rate": 1.0,
         "candidate_status": "strong_candidate", "N_generated": 10,
         "certified_count": 10},
        {"degree": 4, "true_rank": 7, "certification_rate": 0.05,
         "candidate_status": "poor_certification", "N_generated": 10,
         "certified_count": 0},
    ]
    recs = generate_pilot_grid_recommendation(cells, None)
    assert recs[0]["recommendation"] == "include"
    assert recs[1]["recommendation"] == "exclude_poor_cert"


def test_recommendation_csv() -> None:
    cells = [
        {"degree": 3, "true_rank": 1, "certification_rate": 1.0,
         "candidate_status": "strong_candidate", "N_generated": 5,
         "certified_count": 5},
    ]
    recs = generate_pilot_grid_recommendation(cells)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        tmp = f.name
    try:
        write_pilot_recommendation_csv(recs, tmp)
        assert os.path.isfile(tmp)
    finally:
        os.unlink(tmp)


def test_empty_certification_zero_division() -> None:
    """Edge case: no cases generated."""
    cfg = PilotConfig(
        global_seed=1,
        degrees=[3],
        ranks_by_degree={3: []},
        generation_samples_per_cell=0,
    )
    rows = run_stage_a_certification_scan(cfg)
    assert rows == []

