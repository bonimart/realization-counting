import random
from collections import Counter, defaultdict
from collections.abc import Callable

from realization_counting.bigraph import Biedge, BiedgeId, Bigraph

type BiedgeSelector = Callable[[Bigraph], BiedgeId]


def first(bigraph: Bigraph) -> BiedgeId:
    return 0


def last(bigraph: Bigraph) -> BiedgeId:
    return len(bigraph) - 1


def random_selector(rng: random.Random) -> BiedgeSelector:
    return lambda bigraph: rng.randrange(len(bigraph))


class _Side:
    """Degrees (with multiplicity) and neighbourhoods of one side of a bigraph."""

    def __init__(self, edges) -> None:
        self.degree = Counter()
        self.neighbours = defaultdict(set)
        for u, v in edges:
            self.degree[u] += 1
            self.degree[v] += 1
            self.neighbours[u].add(v)
            self.neighbours[v].add(u)

    def triangles(self, u, v) -> int:
        return len(self.neighbours[u] & self.neighbours[v])


type Score = Callable[[Biedge, list[_Side]], int]


def triangles(biedge, sides: list[_Side]) -> int:
    return sum(side.triangles(*edge) for edge, side in zip(biedge, sides))


def negated(score: Score) -> Score:
    return lambda biedge, sides: -score(biedge, sides)


def scored(score: Score, min_biedges: int = 0) -> BiedgeSelector:
    """
    Select the biedge with the lowest score, ties go to the lower index.

    For bigraphs with fewer than `min_biedges` biedges, the first biedge is selected
    as score calculation may not pay off on smaller inputs.
    """

    def select(bigraph: Bigraph) -> BiedgeId:
        if len(bigraph) < min_biedges:
            return 0
        sides = [_Side([biedge[s] for biedge in bigraph]) for s in (0, 1)]
        return min(
            range(len(bigraph)),
            key=lambda i: score(bigraph[i], sides),
        )

    return select


SELECTOR_FACTORIES: dict[str, Callable[[], BiedgeSelector | None]] = {
    "first": lambda: None,
    "last": lambda: last,
    "random": lambda: random_selector(random.Random(0)),
    "fewest_triangles": lambda: scored(triangles, min_biedges=10),
    "most_triangles": lambda: scored(negated(triangles), min_biedges=10),
}
