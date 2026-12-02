"""Tests for Double Vandermonde initial-node generation."""

import numpy as np
import pytest

from ternary_waring.double_vandermonde_sparse.initialization import (
    generate_initial_bc,
)


def test_generated_starts_have_requested_shapes_and_distinct_nodes() -> None:
    starts = generate_initial_bc(2, 3, n_starts=8, seed=2026, scale=1.5)

    assert len(starts) == 8
    for b, c in starts:
        assert b.shape == (2,)
        assert c.shape == (3,)
        assert len(np.unique(b)) == len(b)
        assert len(np.unique(c)) == len(c)
        assert np.all(np.abs(b) <= 1.5)
        assert np.all(np.abs(c) <= 1.5)


def test_fixed_seed_is_reproducible() -> None:
    first = generate_initial_bc(2, 2, n_starts=8, seed=2026)
    second = generate_initial_bc(2, 2, n_starts=8, seed=2026)

    for (first_b, first_c), (second_b, second_c) in zip(first, second):
        np.testing.assert_array_equal(first_b, second_b)
        np.testing.assert_array_equal(first_c, second_c)


def test_different_seeds_change_a_random_start() -> None:
    first = generate_initial_bc(2, 2, n_starts=8, seed=2026)
    second = generate_initial_bc(2, 2, n_starts=8, seed=2027)

    assert any(
        not np.array_equal(first_b, second_b)
        or not np.array_equal(first_c, second_c)
        for (first_b, first_c), (second_b, second_c) in zip(first[1:], second[1:])
    )


def test_m2_n2_generates_eight_valid_starts() -> None:
    starts = generate_initial_bc(2, 2, n_starts=8, seed=2026)

    assert len(starts) == 8
    np.testing.assert_array_equal(starts[0][0], [-1.0, 1.0])
    np.testing.assert_array_equal(starts[0][1], [-1.0, 1.0])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"m": 0, "n": 1}, ValueError),
        ({"m": 1, "n": 0}, ValueError),
        ({"m": 1, "n": 1, "n_starts": 0}, ValueError),
        ({"m": 1, "n": 1, "scale": 0.0}, ValueError),
    ],
)
def test_invalid_generation_arguments_raise(
    kwargs: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        generate_initial_bc(**kwargs)
