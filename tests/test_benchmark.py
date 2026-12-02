import numpy as np
import pytest

from ternary_waring import generate_waring_polynomial
from ternary_waring.benchmark import (
    BenchmarkResult,
    benchmark_case,
    generate_benchmark_cases,
    run_exact_benchmark,
    summarize_benchmark,
)


def test_benchmark_case_rank_1() -> None:
    """Benchmark a rank-1 quartic."""
    poly = generate_waring_polynomial(4, [5], [(1, 2, 3)])

    result = benchmark_case(poly, planted_terms=1)

    assert result.success
    assert result.rank_certified
    assert result.recovered_rank == 1
    assert result.residual is not None and result.residual < 1e-10
    assert result.error_type is None


def test_benchmark_case_rank_3() -> None:
    """Benchmark the standard rank-3 quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[1, 2, 3],
        factors=[(1, 1, 2), (1, 2, 1), (1, -1, 1)],
    )

    result = benchmark_case(poly, planted_terms=3)

    assert result.success
    assert result.rank_certified
    assert result.recovered_rank == 3
    assert result.residual is not None and result.residual < 1e-10


def test_benchmark_case_rank_2() -> None:
    """Benchmark a rank-2 quartic."""
    poly = generate_waring_polynomial(
        4,
        weights=[2, -3],
        factors=[(1, -1, 2), (1, 3, -1)],
    )

    result = benchmark_case(poly, planted_terms=2)

    assert result.success
    assert result.rank_certified
    assert result.recovered_rank == 2
    assert result.residual is not None and result.residual < 1e-10


def test_benchmark_lower_bound_recorded() -> None:
    """Catalecticant lower bound is recorded correctly."""
    poly = generate_waring_polynomial(4, [1, 2, 3],
                                      [(1, 1, 2), (1, 2, 1), (1, -1, 1)])
    result = benchmark_case(poly, planted_terms=3)
    assert result.lower_bound == 3


def test_generate_benchmark_cases_reproducible() -> None:
    """Fixed seed produces identical cases."""
    cases1 = generate_benchmark_cases([3], [1, 2], 2, seed=42)
    cases2 = generate_benchmark_cases([3], [1, 2], 2, seed=42)

    assert len(cases1) == len(cases2)
    for (p1, r1, w1, f1), (p2, r2, w2, f2) in zip(cases1, cases2):
        assert r1 == r2
        assert w1 == w2
        assert f1 == f2
        assert np.allclose(p1.ordinary_vector(), p2.ordinary_vector())


def test_run_exact_benchmark_small() -> None:
    """Small batch benchmark runs without error."""
    results = run_exact_benchmark(
        degrees=[3],
        ranks=[1, 2],
        samples_per_setting=2,
        seed=123,
    )

    assert len(results) == 4  # 1 degree * 2 ranks * 2 samples
    for r in results:
        assert isinstance(r, BenchmarkResult)
        assert r.runtime_seconds >= 0


def test_summarize_benchmark() -> None:
    """Summary statistics are computed correctly."""
    results = run_exact_benchmark(
        degrees=[4],
        ranks=[1],
        samples_per_setting=2,
        seed=456,
    )

    summary = summarize_benchmark(results)

    assert summary["total"] == 2
    assert "overall_success_rate" in summary
    assert "by_degree" in summary
    assert "by_rank" in summary
    assert "by_dr" in summary
