import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

from realization_counting.bigraph import BiedgeId, Bigraph, Edge, NodeId

type BiedgeSelector = Callable[[Bigraph], BiedgeId]


def first(bigraph: Bigraph) -> BiedgeId:
    return 0


def last(bigraph: Bigraph) -> BiedgeId:
    return len(bigraph) - 1


def random_selector(rng: random.Random) -> BiedgeSelector:
    return lambda bigraph: rng.randrange(len(bigraph))


type Neighbours = dict[NodeId, Counter[NodeId]]
"""Neighbour of each node, mapped to the number of parallel edges to it."""


def _neighbours(edges: Iterable[Edge]) -> Neighbours:
    neighbours: Neighbours = defaultdict(Counter)
    for u, v in edges:
        neighbours[u][v] += 1
        neighbours[v][u] += 1
    return neighbours


def triangles(bigraph: Bigraph) -> list[int]:
    def _triangles(edge: Edge, neighbours: Neighbours) -> int:
        """Triangles containing the edge.

        Parallel edges count separately: every pair of edges `uw`, `vw` closes
        a triangle with `uv`.
        """
        u, v = edge
        if u == v:
            return 0
        return sum(
            neighbours[u][w] * neighbours[v][w]
            for w in neighbours[u].keys() & neighbours[v]
        )

    # stores neighbours for left / right subgraph
    neighbours = [_neighbours([biedge[i] for biedge in bigraph]) for i in (0, 1)]
    return [
        sum(_triangles(edge, n) for edge, n in zip(biedge, neighbours))
        for biedge in bigraph
    ]


def fewest_triangles(min_biedges: int = 0) -> BiedgeSelector:
    def select(bigraph: Bigraph) -> BiedgeId:
        if len(bigraph) < min_biedges:
            return 0
        n_triangles = triangles(bigraph)
        return min(range(len(bigraph)), key=lambda i: n_triangles[i])

    return select


def most_triangles(min_biedges: int = 0) -> BiedgeSelector:
    def select(bigraph: Bigraph) -> BiedgeId:
        if len(bigraph) < min_biedges:
            return 0
        n_triangles = triangles(bigraph)
        return max(range(len(bigraph)), key=lambda i: n_triangles[i])

    return select


SELECTORS: dict[str, BiedgeSelector] = {
    "first": first,
    "last": last,
    "random": random_selector(random.Random(0)),
    "fewest_triangles": fewest_triangles(min_biedges=5),
    "most_triangles": most_triangles(min_biedges=5),
}
