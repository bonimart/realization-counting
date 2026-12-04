import random
from functools import partial

import pyrigi
import pytest
from pyrigi import graphDB

from realization_counting.measure.preprocess import (
    has_no_zero_extension,
    preprocess,
    shuffle_nodes,
)


@pytest.mark.parametrize(
    "graph, no_zero_extensions",
    [
        [graphDB.Complete(3), False],
        [graphDB.Diamond(), False],
        [graphDB.ThreePrism(), True],
        [graphDB.Complete(4), True],
    ],
)
def test_has_no_zero_extension(graph, no_zero_extensions):
    assert has_no_zero_extension(graph) == no_zero_extensions


def increment_nodes(graph: pyrigi.Graph) -> pyrigi.Graph:
    out = pyrigi.Graph()
    for node in graph.nodes:
        out.add_node(node + 1)
    return out


@pytest.mark.parametrize(
    "graphs, funcs, result",
    [
        [
            [graphDB.Complete(3), graphDB.Diamond()],
            [partial(map, increment_nodes)],
            list(map(increment_nodes, [graphDB.Complete(3), graphDB.Diamond()])),
        ],
        [
            [graphDB.Diamond(), graphDB.ThreePrism()],
            [partial(filter, has_no_zero_extension)],
            [graphDB.ThreePrism()],
        ],
        [
            [graphDB.Complete(4)],
            [partial(filter, has_no_zero_extension), partial(map, increment_nodes)],
            [increment_nodes(graphDB.Complete(4))],
        ],
    ],
)
def test_preprocess(graphs, funcs, result):
    assert list(preprocess(graphs, *funcs)) == result


class ReverseRng(random.Random):
    def sample(self, population, k, *, counts=None):
        return list(reversed(population))[:k]


@pytest.mark.parametrize(
    "graph, result",
    [[pyrigi.Graph([(0, 1)]), pyrigi.Graph([(1, 0)])]],
)
def test_shuffle_nodes_with_fixed_rng(graph, result):
    assert shuffle_nodes(graph, ReverseRng()) == result
