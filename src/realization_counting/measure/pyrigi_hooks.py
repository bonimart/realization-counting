import functools
import typing
from dataclasses import dataclass

from realization_counting.biedge_selection import BiedgeSelector
from realization_counting.bigraph import Bigraph, certificate_key
from realization_counting.measure.tracking import Stats

REALIZATION_COUNTING_REC = "_number_of_plane_realizations_min_rigid_dim_2_rec"


def select_first_with(selector: BiedgeSelector):
    """Move the selected biedge to index 0, where pyrigi's recursion branches on it."""

    def decorator[**P, R](
        func: typing.Callable[typing.Concatenate[Bigraph, P], R],
    ) -> typing.Callable[typing.Concatenate[Bigraph, P], R]:
        @functools.wraps(func)
        def wrapper(bigraph: Bigraph, *args: P.args, **kwargs: P.kwargs) -> R:
            i = selector(bigraph)
            return func([bigraph[i], *bigraph[:i], *bigraph[i + 1 :]], *args, **kwargs)

        return wrapper

    return decorator


@dataclass
class CacheStats(Stats):
    cache_hits: int = 0
    cache_misses: int = 0

    def reset(self) -> None:
        self.cache_hits = self.cache_misses = 0

    def update(self, hit: bool):
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1


def memoized(stats: CacheStats):
    cache = {}

    def decorator[**P, R](
        func: typing.Callable[typing.Concatenate[Bigraph, P], R],
    ) -> typing.Callable[typing.Concatenate[Bigraph, P], R]:
        def wrapper(bigraph: Bigraph, *args: P.args, **kwargs: P.kwargs) -> R:
            key = certificate_key(bigraph)
            cache_hit = key in cache
            stats.update(cache_hit)
            if cache_hit:
                return cache[key]
            cache[key] = func(bigraph, *args, **kwargs)
            return cache[key]

        return wrapper

    return decorator
