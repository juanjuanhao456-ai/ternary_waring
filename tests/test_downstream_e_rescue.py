"""Tests for downstream E_joint_eigen reuse on C-rescue checkpoints.

Tests focus on orchestration correctness: checkpoint selection,
solver-order combo enumeration, strategy wiring, checkpoint/resume,
status counting, and CSV schemas.  The underlying math of the
E-rescue strategies is covered by test_joint_eigen_experiments.py.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

import ternary_waring.downstream_e_rescue as der


def _source_checkpoint(
    case_id="d04_r02_i0000",
    degree=4,
    true_rank=2,
    *,
    escaped=True,
    rescued=False,
    stage="E_joint_eigen",
):
    return {
        "completed": True,
        "case_id": case_id,
        "degree": degree,
        "true_rank": true_rank,
        "c_stage_escaped": escaped,
        "full_rescued": rescued,
        "downstream_failure_stage": stage,
        "first_c_escape_transform": "YpZ",
        "attempt_results": [
            {
                "transform_id": "YpZ",
                "c_stage_passed": escaped,
                "solver_success": rescued,
            }
        ],
    }


def _write_source_checkpoint(source_dir, data):
    checkpoint_dir = os.path.join(source_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(
        os.path.join(checkpoint_dir, f"{data['case_id']}.json"),
        "w",
        encoding="utf-8",
    ) as fh:
        json.dump(data, fh)


class TestSelectDownstreamCases:
    def test_filters_escaped_unrescued_e_stage(self, tmp_path):
        _write_source_checkpoint(
            tmp_path, _source_checkpoint(case_id="d04_r02_i0000"))
        _write_source_checkpoint(
            tmp_path, _source_checkpoint(case_id="d04_r02_i0001", rescued=True))
        _write_source_checkpoint(
            tmp_path, _source_checkpoint(case_id="d04_r02_i0002", escaped=False))
        _write_source_checkpoint(
            tmp_path, _source_checkpoint(case_id="d04_r02_i0003", stage="F_weights"))

        selected = der.select_downstream_cases(str(tmp_path))
        assert [c["case_id"] for c in selected] == ["d04_r02_i0000"]

    def test_include_all_downstream(self, tmp_path):
        _write_source_checkpoint(
            tmp_path, _source_checkpoint(case_id="d04_r02_i0000"))
        _write_source_checkpoint(
            tmp_path, _source_checkpoint(case_id="d04_r02_i0003", stage="F_weights"))

        selected = der.select_downstream_cases(str(tmp_path), e_stage_only=False)
        assert sorted(c["case_id"] for c in selected) == [
            "d04_r02_i0000", "d04_r02_i0003"]

    def test_missing_checkpoint_dir_returns_empty(self, tmp_path):
        assert der.select_downstream_cases(str(tmp_path)) == []

    def test_parse_case_index(self):
        assert der._parse_case_index("d04_r03_i0007") == 7
        assert der._parse_case_index("no_index") == 0

    def test_escape_transform_candidates(self):
        checkpoint = {
            "first_c_escape_transform": "ZpX",
            "attempt_results": [
                {"transform_id": "YpZ", "c_stage_passed": True, "solver_success": False},
                {"transform_id": "I", "c_stage_passed": False, "solver_success": False},
                {"transform_id": "YpZ", "c_stage_passed": True, "solver_success": False},
            ],
        }
        assert der._escape_transform_candidates(checkpoint) == ["YpZ", "ZpX"]


class TestFindEscapeCombos:
    def test_enumerates_charts_then_p_in_solver_order(self, tmp_path, monkeypatch):
        calls = []

        def fake_apolar(poly, p_val):
            calls.append(("apolar", p_val))
            return object(), None

        def fake_dehomogenize(relations, chart=None):
            calls.append(("dehom", chart))
            return object()

        def fake_basis(affine, rank):
            if rank != 2:
                raise RuntimeError("wrong rank")
            if (calls[-1][1], calls[-3][1]) == ("x", 1):
                raise RuntimeError("C-stage failure")
            return [((0, 0), (1, 0), (0, 1))]

        My = np.eye(2)
        Mz = np.diag([1.0, 2.0])

        def fake_matrices(affine, basis):
            return My, Mz

        monkeypatch.setattr(der, "apolar_relations", fake_apolar)
        monkeypatch.setattr(der, "dehomogenize_relations", fake_dehomogenize)
        monkeypatch.setattr(der, "quotient_basis", fake_basis)
        monkeypatch.setattr(der, "multiplication_matrices", fake_matrices)

        poly = SimpleNamespace(degree=3)
        combos = der.find_escape_combos(poly, true_rank=2)

        assert [c[0] for c in combos] == ["x", "y", "y", "z", "z"]
        assert [c[1] for c in combos] == [2, 1, 2, 1, 2]
        for _, _, my, mz, basis in combos:
            assert my is My
            assert mz is Mz
            assert basis


class TestRunDownstreamERescueOnCase:
    def test_rescued_via_strategy_b(self, monkeypatch):
        checkpoint = _source_checkpoint()

        monkeypatch.setattr(der, "generate_synthetic_case", lambda d, r, s, i: SimpleNamespace(
            polynomial=SimpleNamespace(degree=4)))
        monkeypatch.setattr(der, "_transform_matrix_by_id", lambda: {
            "YpZ": np.eye(3)})
        monkeypatch.setattr(der, "transform_polynomial", lambda poly, A: SimpleNamespace(
            degree=4))

        My = np.eye(2)
        Mz = np.diag([1.0, 2.0])
        monkeypatch.setattr(der, "find_escape_combos", lambda poly, rank: [
            ("x", 2, My, Mz, [((0, 0), (1, 0), (0, 1))])])

        strategy_calls = []

        def fake_strategy(name, my, mz, tol):
            strategy_calls.append(name)
            if name in ("strategy_0", "strategy_A"):
                return None
            return [(0.5, 1.5), (2.0, 3.0)], 1e-12, 1.0, 2.0, "combined", 3

        monkeypatch.setattr(der, "_run_strategy", fake_strategy)
        monkeypatch.setattr(der, "recover_weights", lambda poly, points, chart: [1.0, 2.0])
        monkeypatch.setattr(
            der, "reconstruct_from_affine_points",
            lambda degree, points, weights, chart: "reconstructed")
        monkeypatch.setattr(
            der, "decomposition_residual", lambda poly, reconstructed: 1e-12)

        captured = {}

        def fake_inverse(result, A, original_poly, residual_tol):
            captured["chart"] = result.chart
            captured["points"] = result.affine_points
            captured["weights"] = result.weights
            return True, 1e-13, None

        monkeypatch.setattr(der, "_inverse_map_decomposition", fake_inverse)

        result = der.run_downstream_e_rescue_on_case(checkpoint)

        assert result.rescued is True
        assert result.escape_transform_used == "YpZ"
        assert result.escape_chart == "x"
        assert result.escape_p == 2
        assert result.best_strategy == "strategy_B"
        assert result.best_alpha == 1.0
        assert result.best_beta == 2.0
        assert result.combination_attempts == 3
        assert result.transformed_residual == 1e-12
        assert result.original_space_residual == 1e-13
        assert strategy_calls == ["strategy_0", "strategy_A", "strategy_B"]
        assert captured["chart"] == "x"
        assert len(captured["points"]) == 2
        assert len(result.attempt_rows) == 3
        assert result.attempt_rows[-1].original_space_success is True

    def test_no_strategy_rescues(self, monkeypatch):
        checkpoint = _source_checkpoint()
        monkeypatch.setattr(der, "generate_synthetic_case", lambda d, r, s, i: SimpleNamespace(
            polynomial=SimpleNamespace(degree=4)))
        monkeypatch.setattr(der, "_transform_matrix_by_id", lambda: {
            "YpZ": np.eye(3)})
        monkeypatch.setattr(der, "transform_polynomial", lambda poly, A: SimpleNamespace(
            degree=4))
        monkeypatch.setattr(der, "find_escape_combos", lambda poly, rank: [
            ("x", 2, np.eye(2), np.eye(2), [((0, 0), (1, 0))])])
        monkeypatch.setattr(der, "_run_strategy", lambda name, my, mz, tol: None)

        result = der.run_downstream_e_rescue_on_case(checkpoint)

        assert result.rescued is False
        assert result.error_message == "no_strategy_rescued_case"
        assert len(result.attempt_rows) == 3
        assert all(row.error_message == "joint_eigen_failed" for row in result.attempt_rows)


class TestCheckpointIO:
    def test_roundtrip_and_fingerprint_strictness(self, tmp_path):
        result = der.DownstreamERescueResult(
            case_id="d04_r02_i0000", degree=4, true_rank=2,
            rescued=True, escape_transform_used="YpZ", escape_chart="x",
            escape_p=2, best_strategy="strategy_B", best_alpha=1.0,
            best_beta=2.0, combination_attempts=3,
            transformed_residual=1e-12, original_space_residual=1e-13,
        )
        result.attempt_rows.append(der.DownstreamAttemptRow(
            case_id="d04_r02_i0000", transform_id="YpZ", combo_index=0,
            chart="x", p=2, strategy="strategy_B", rescued=True,
            original_space_success=True))

        path = der.save_downstream_e_checkpoint(
            str(tmp_path), result, experiment_fingerprint="fp-1")
        assert os.path.isfile(path)

        loaded = der.load_downstream_e_checkpoint(
            str(tmp_path), "d04_r02_i0000", expected_fingerprint="fp-1")
        assert loaded is not None
        assert loaded["rescued"] is True

        restored = der.downstream_e_dict_to_result(loaded)
        assert restored.case_id == result.case_id
        assert restored.best_strategy == "strategy_B"
        assert len(restored.attempt_rows) == 1

        assert der.load_downstream_e_checkpoint(
            str(tmp_path), "d04_r02_i0000", expected_fingerprint="fp-2") is None
        with pytest.raises(ValueError):
            der.load_downstream_e_checkpoint(
                str(tmp_path), "d04_r02_i0000",
                expected_fingerprint="fp-2", strict=True)

    def test_missing_checkpoint_returns_none(self, tmp_path):
        assert der.load_downstream_e_checkpoint(str(tmp_path), "nope") is None


class TestCSVWriters:
    def test_schemas(self, tmp_path):
        result = der.DownstreamERescueResult(
            case_id="d04_r02_i0000", degree=4, true_rank=2, rescued=True,
            escape_transform_used="YpZ", escape_chart="x", escape_p=2,
            best_strategy="strategy_B", best_alpha=1.0, best_beta=2.0)
        result.attempt_rows.append(der.DownstreamAttemptRow(
            case_id="d04_r02_i0000", transform_id="YpZ", combo_index=0,
            chart="x", p=2, strategy="strategy_B", rescued=True,
            alpha=1.0, beta=2.0, original_space_success=True))

        case_path = os.path.join(str(tmp_path), "cases.csv")
        attempt_path = os.path.join(str(tmp_path), "attempts.csv")
        der.write_downstream_e_case_csv([result], case_path)
        der.write_downstream_e_attempts_csv([result], attempt_path)

        import csv
        with open(case_path, encoding="utf-8") as fh:
            case_rows = list(csv.DictReader(fh))
        with open(attempt_path, encoding="utf-8") as fh:
            attempt_rows = list(csv.DictReader(fh))

        assert len(case_rows) == 1
        assert case_rows[0]["case_id"] == "d04_r02_i0000"
        assert case_rows[0]["rescued"] == "True"
        assert case_rows[0]["best_strategy"] == "strategy_B"
        assert len(attempt_rows) == 1
        assert attempt_rows[0]["original_space_success"] == "True"


class TestRunner:
    def test_resume_skips_completed_checkpoint(self, tmp_path, monkeypatch):
        source_dir = tmp_path / "source"
        output_dir = tmp_path / "output"
        _write_source_checkpoint(
            source_dir, _source_checkpoint(case_id="d04_r02_i0000"))
        _write_source_checkpoint(
            source_dir, _source_checkpoint(case_id="d04_r02_i0001"))
        cases = der.select_downstream_cases(str(source_dir))
        assert len(cases) == 2

        fingerprint = der.build_downstream_e_fingerprint(
            source_dir=str(source_dir),
            expected_case_count=2,
            residual_tol=1e-10,
            case_timeout_seconds=None,
        )
        done = der.DownstreamERescueResult(
            case_id="d04_r02_i0000", degree=4, true_rank=2, rescued=True,
            best_strategy="strategy_B")
        der.save_downstream_e_checkpoint(
            str(output_dir), done, experiment_fingerprint=fingerprint)

        worker_calls = []

        def fake_worker(payload):
            worker_calls.append(payload["checkpoint"]["case_id"])
            return der.DownstreamERescueResult(
                case_id=payload["checkpoint"]["case_id"],
                degree=4, true_rank=2)

        monkeypatch.setattr(der, "_worker_run_one_case", fake_worker)

        run = der.run_downstream_e_rescue_cases(
            cases,
            source_dir=str(source_dir),
            output_dir=str(output_dir),
            workers=1,
            resume=True,
        )

        assert worker_calls == ["d04_r02_i0001"]
        assert run.is_complete is True
        assert len(run.completed_results) == 2
        assert run.completed_results[0].case_id == "d04_r02_i0000"
        assert run.completed_results[0].rescued is True


class TestStatus:
    def test_counts(self, tmp_path):
        source_dir = tmp_path / "source"
        output_dir = tmp_path / "output"
        _write_source_checkpoint(
            source_dir, _source_checkpoint(case_id="d04_r02_i0000"))
        _write_source_checkpoint(
            source_dir, _source_checkpoint(case_id="d04_r02_i0001"))
        _write_source_checkpoint(
            source_dir, _source_checkpoint(case_id="d04_r02_i0002"))

        fingerprint = der.build_downstream_e_fingerprint(
            source_dir=str(source_dir),
            expected_case_count=3,
            residual_tol=1e-10,
            case_timeout_seconds=None,
        )
        der.save_downstream_e_checkpoint(
            str(output_dir),
            der.DownstreamERescueResult(
                case_id="d04_r02_i0000", degree=4, true_rank=2, rescued=True),
            experiment_fingerprint=fingerprint)

        status = der.compute_downstream_e_status(
            str(source_dir), str(output_dir),
            expected_fingerprint=fingerprint)

        assert status["total_cases"] == 3
        assert status["completed"] == 1
        assert status["completed_rescued"] == 1
        assert status["remaining"] == 2
        assert status["pct_complete"] == pytest.approx(100.0 / 3.0)
