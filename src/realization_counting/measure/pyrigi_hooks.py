import functools
import typing
from copy import copy
from dataclasses import dataclass, field

from realization_counting.biedge_selection import BiedgeSelector
from realization_counting.bigraph import Biedge, Bigraph, certificate_key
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
    cache: dict = field(default_factory=dict, repr=False)

    def reset(self) -> None:
        self.cache_hits = self.cache_misses = 0
        self.cache.clear()

    def update(self, hit: bool):
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def export(self):
        return {"cache_hits": self.cache_hits, "cache_misses": self.cache_misses}


def memoized(stats: CacheStats):
    def decorator[**P, R](
        func: typing.Callable[typing.Concatenate[Bigraph, P], R],
    ) -> typing.Callable[typing.Concatenate[Bigraph, P], R]:
        def wrapper(bigraph: Bigraph, *args: P.args, **kwargs: P.kwargs) -> R:
            key = certificate_key(bigraph)
            cache_hit = key in stats.cache
            stats.update(cache_hit)
            if cache_hit:
                return stats.cache[key]
            stats.cache[key] = func(bigraph, *args, **kwargs)
            return stats.cache[key]

        return wrapper

    return decorator


@dataclass
class PseudoLamanStats(Stats):
    calls: int = 0
    weighted: int = 0
    passed: int = 0

    def reset(self) -> None:
        self.calls = self.weighted = self.passed = 0

    def update(self, bigraph: Bigraph, result: bool):
        self.calls += 1
        self.weighted += len(bigraph)
        self.passed += result

    def export(self):
        return {
            "pseudo_laman_calls": self.calls,
            "pseudo_laman_weighted": self.weighted,
            "pseudo_laman_passed": self.passed,
        }


def track_pseudo_laman(stats: PseudoLamanStats):
    """Record each pseudo-Laman check together with its outcome."""

    def decorator(
        func: typing.Callable[[Bigraph], bool],
    ) -> typing.Callable[[Bigraph], bool]:
        @functools.wraps(func)
        def wrapper(bigraph: Bigraph) -> bool:
            result = func(bigraph)
            stats.update(bigraph, result)
            return result

        return wrapper

    return decorator


def remove_biedges_from_end(biedges: Bigraph, select: list[Biedge]) -> Bigraph:
    """Replace pyrigi's `_remove_biedges`, searching from the end but keeping the order."""
    rest = copy(biedges)
    rest.reverse()
    for be in select:
        rest.remove(be)
    rest.reverse()
    return rest
