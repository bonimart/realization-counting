import random
from collections.abc import Callable

from realization_counting.bigraph import BiedgeId, Bigraph, triangles_by_biedge

type BiedgeSelector = Callable[[Bigraph], BiedgeId]


def first(bigraph: Bigraph) -> BiedgeId:
    return 0


def last(bigraph: Bigraph) -> BiedgeId:
    return len(bigraph) - 1


def random_selector(rng: random.Random) -> BiedgeSelector:
    return lambda bigraph: rng.randrange(len(bigraph))


def fewest_triangles(min_biedges: int = 0) -> BiedgeSelector:
    def select(bigraph: Bigraph) -> BiedgeId:
        if len(bigraph) < min_biedges:
            return 0
        scores = triangles_by_biedge(bigraph)
        return min(range(len(bigraph)), key=lambda i: scores[i])

    return select


def most_triangles(min_biedges: int = 0) -> BiedgeSelector:
    def select(bigraph: Bigraph) -> BiedgeId:
        if len(bigraph) < min_biedges:
            return 0
        scores = triangles_by_biedge(bigraph)
        return max(range(len(bigraph)), key=lambda i: scores[i])

    return select


SELECTORS: dict[str, BiedgeSelector] = {
    "first": first,
    "last": last,
    "random": random_selector(random.Random(0)),
    "fewest_triangles": fewest_triangles(min_biedges=5),
    "most_triangles": most_triangles(min_biedges=5),
}
