import random

import pytest

from realization_counting.biedge_selection import (
    fewest_triangles,
    first,
    last,
    most_triangles,
    random_selector,
)


@pytest.mark.parametrize(
    "bigraph",
    [
        [((0, 1), (1, 0))],
        [((0, 1), (1, 0)), ((1, 0), (0, 1))],
    ],
)
def test_first(bigraph):
    assert first(bigraph) == 0


@pytest.mark.parametrize(
    "bigraph",
    [
        [((0, 1), (1, 0))],
        [((0, 1), (1, 0)), ((1, 0), (0, 1))],
    ],
)
def test_last(bigraph):
    assert last(bigraph) == len(bigraph) - 1


class FixedRandom(random.Random):
    def randrange(self, start, stop=None, step=1):
        assert stop is None
        return min(1, start)


@pytest.mark.parametrize(
    "bigraph",
    [
        [((0, 1), (1, 0)), ((1, 0), (0, 1))],
        [((0, 1), (1, 0)), ((1, 0), (0, 1)), ((1, 0), (0, 1))],
    ],
)
def test_random(bigraph):
    assert random_selector(FixedRandom())(bigraph) == 1


@pytest.mark.parametrize(
    "bigraph, result",
    [
        [[((0, 1), (0, 1))], 0],
        [
            [((0, 1), (0, 0)), ((1, 2), (0, 0)), ((2, 0), (0, 0))],
            0,
        ],  # 1 triangle -> tie, should default to 0
        [
            [((0, 1), (0, 0)), ((1, 2), (0, 0)), ((2, 0), (0, 0)), ((0, 0), (0, 1))],
            3,
        ],
        [
            [((0, 1), (1, 2)), ((1, 2), (2, 0)), ((2, 0), (1, 0)), ((0, 1), (0, 1))],
            3,
        ],
    ],
)
def test_fewest_triangles(bigraph, result):
    assert fewest_triangles()(bigraph) == result


@pytest.mark.parametrize(
    "bigraph, result",
    [
        [[((0, 1), (0, 1))], 0],
        [
            [((0, 1), (0, 0)), ((1, 2), (0, 0)), ((2, 0), (0, 0))],
            0,
        ],  # 1 triangle -> tie, should default to 0
        [
            [((0, 1), (0, 0)), ((1, 2), (0, 0)), ((2, 0), (0, 0)), ((0, 0), (0, 1))],
            0,
        ],
        [
            [((0, 1), (1, 2)), ((1, 2), (2, 0)), ((2, 0), (1, 0)), ((0, 1), (0, 1))],
            1,
        ],
    ],
)
def test_most_triangles(bigraph, result):
    assert most_triangles()(bigraph) == result
