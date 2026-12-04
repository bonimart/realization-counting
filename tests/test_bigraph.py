import pytest

from realization_counting.bigraph import (
    neighbours,
    subgraphs,
    triangles_by_biedge,
    triangles_by_edge,
)


@pytest.mark.parametrize(
    "bigraph, left, right",
    [
        [
            [((0, 1), (1, 0))],
            [(0, 1)],
            [(1, 0)],
        ],
    ],
)
def test_subgraphs(bigraph, left, right):
    assert subgraphs(bigraph) == (left, right)


@pytest.mark.parametrize(
    "graph, result",
    [
        [[(0, 1)], {0: {1: 1}, 1: {0: 1}}],
        [[(0, 1), (1, 2), (1, 2)], {0: {1: 1}, 1: {0: 1, 2: 2}, 2: {1: 2}}],
    ],
)
def test_neighbours(graph, result):
    assert neighbours(graph) == result


@pytest.mark.parametrize(
    "graph, result",
    [
        [[(0, 1)], {0: 0}],
        [[(0, 1), (1, 2), (2, 0)], {0: 1, 1: 1, 2: 1}],  # 1 triangle
        [[(0, 1), (1, 2), (2, 0), (0, 0)], {0: 1, 1: 1, 2: 1, 3: 0}],  # loop
        [[(0, 1), (1, 2), (2, 0), (2, 0)], {0: 2, 1: 2, 2: 1, 3: 1}],  # parallel edge
    ],
)
def test_triangles_by_edge(graph, result):
    assert triangles_by_edge(graph) == result


@pytest.mark.parametrize(
    "bigraph, result",
    [
        [[((0, 1), (0, 1))], {0: 0}],
        [
            [((0, 1), (0, 0)), ((1, 2), (0, 0)), ((2, 0), (0, 0))],
            {0: 1, 1: 1, 2: 1},
        ],  # 1 triangle
        [
            [((0, 1), (0, 0)), ((1, 2), (0, 0)), ((2, 0), (0, 0)), ((0, 0), (0, 1))],
            {0: 1, 1: 1, 2: 1, 3: 0},
        ],  # loop
        [
            [((0, 1), (1, 2)), ((1, 2), (2, 0)), ((2, 0), (1, 0)), ((0, 1), (0, 1))],
            {0: 3, 1: 4, 2: 3, 3: 2},
        ],  # parallel edges
    ],
)
def test_triangles_by_biedge(bigraph, result):
    assert triangles_by_biedge(bigraph) == result
