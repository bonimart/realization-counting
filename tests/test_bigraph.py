import pyrigi
import pytest
from pyrigi import graphDB

from realization_counting.bigraph import (
    Bigraph,
    certificate_key,
    from_networkx,
    from_subgraphs,
    neighbours,
    subgraphs,
    triangles_by_biedge,
    triangles_by_edge,
)


@pytest.mark.parametrize(
    "left, right",
    [[graphDB.Complete(2), graphDB.Complete(3)], [graphDB.Cycle(4), graphDB.Diamond()]],
)
def test_from_subgraphs_throws_on_different_length(left, right):
    with pytest.raises(ValueError):
        from_subgraphs(left, right)


@pytest.mark.parametrize(
    "left, right, bigraph",
    [
        [graphDB.Complete(2), graphDB.Complete(2), [((0, 1), (0, 1))]],
    ],
)
def test_from_subgraphs(left, right, bigraph):
    assert from_subgraphs(left, right) == bigraph


@pytest.mark.parametrize(
    "bigraph, left, right",
    [
        [
            from_subgraphs(graphDB.Complete(3), graphDB.Complete(3)),
            from_networkx(graphDB.Complete(3)),
            from_networkx(graphDB.Complete(3)),
        ],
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
        [from_networkx(graphDB.Complete(3)), {0: 1, 1: 1, 2: 1}],  # 1 triangle
        [
            from_networkx(graphDB.Complete(3) + pyrigi.Graph([(2, 2)])),
            {0: 1, 1: 1, 2: 1, 3: 0},
        ],  # loop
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


def inc_node_numbers(bigraph: Bigraph) -> Bigraph:
    out = []
    for (u1, v1), (u2, v2) in bigraph:
        out.append(((u1 + 1, v1 + 1), (u2 + 1, v2 + 1)))
    return out


@pytest.mark.parametrize(
    "b1, b2",
    [
        [[((0, 1), (0, 1))], [((1, 2), (1, 2))]],
        [
            from_subgraphs(graphDB.Complete(7), graphDB.Complete(7)),
            inc_node_numbers(from_subgraphs(graphDB.Complete(7), graphDB.Complete(7))),
        ],
    ],
)
def test_certificate_key_labelling_invariance(b1, b2):
    assert certificate_key(b1) == certificate_key(b2)
