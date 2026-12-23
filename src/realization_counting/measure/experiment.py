import random
import time
import typing
from contextlib import ExitStack
from dataclasses import dataclass

import polars as pl
import pyrigi
import pyrigi.graph._rigidity.realization_counting as rc

from realization_counting.biedge_selection import BiedgeSelector
from realization_counting.measure.pyrigi_hooks import (
    REALIZATION_COUNTING_REC,
    CacheStats,
    PseudoLamanStats,
    memoized,
    select_first_with,
    shuffle_biedges_with,
    track_pseudo_laman,
)
from realization_counting.measure.results import (
    GraphMeasurement,
    measurements_to_dataframe,
)
from realization_counting.measure.tracking import Stats, patched, tracked


@dataclass
class BigraphWeightedCallCount(Stats):
    prefix: str = ""
    calls: int = 0
    weighted: int = 0

    def reset(self):
        self.calls = self.weighted = 0

    def update(self, bigraph: list, *args, **kwargs):
        self.calls += 1
        self.weighted += len(bigraph)

    def export(self):
        return {
            f"{self.prefix}calls": self.calls,
            f"{self.prefix}weighted": self.weighted,
        }


def merge_exports(stats: typing.Iterable[Stats]) -> dict[str, typing.Any]:
    merged: dict[str, typing.Any] = {}
    for s in stats:
        exported = s.export()
        if dupes := merged.keys() & exported.keys():
            raise ValueError(f"duplicate stat keys: {dupes}")
        merged |= exported
    return merged


def measure_graph_function(
    graphs: typing.Iterable[pyrigi.Graph],
    func: typing.Callable[[pyrigi.Graph], typing.Any],
    stats: typing.Iterable[Stats],
) -> list[GraphMeasurement]:
    """Time `func` on each graph and record the recursion stats it produced."""
    measurements = []
    for graph in graphs:
        for stat in stats:
            stat.reset()
        start_time = time.perf_counter()
        func_result = func(graph)
        exec_time = time.perf_counter() - start_time
        measurements.append(
            GraphMeasurement(
                graph_id=graph.to_int(),
                function_result=func_result,
                execution_time_ms=exec_time * 1_000,
                recursion_stats=merge_exports(stats),
            )
        )
    return measurements


def measure_realization_counting(
    graphs: typing.Iterable[pyrigi.Graph],
    selector: BiedgeSelector | None = None,
    memoize: bool = False,
    shuffle_biedges: random.Random | None = None,
) -> pl.DataFrame:
    """Measure pyrigi's `number_of_realizations`, optionally overriding its biedge selection.

    Recursion calls are weighted by the number of biedges on input.
    """
    with ExitStack() as stack:
        stats: list[Stats] = []
        if selector is not None:
            stack.enter_context(
                patched(rc, REALIZATION_COUNTING_REC, select_first_with(selector))
            )
        if memoize:
            cache_stats = CacheStats()
            stack.enter_context(
                patched(rc, REALIZATION_COUNTING_REC, memoized(cache_stats))
            )
            stats.append(cache_stats)
        if shuffle_biedges is not None:
            stack.enter_context(
                patched(rc, "_graph_to_bigraph", shuffle_biedges_with(shuffle_biedges))
            )

        stats.append(
            stack.enter_context(
                tracked(rc, REALIZATION_COUNTING_REC, BigraphWeightedCallCount())
            )
        )
        for helper, prefix in [
            ("_bigraph_contract_delete", "contract_delete_"),
            ("_bigraph_delete_contract", "delete_contract_"),
        ]:
            stats.append(
                stack.enter_context(
                    tracked(rc, helper, BigraphWeightedCallCount(prefix=prefix))
                )
            )
        pseudo_laman_stats = PseudoLamanStats()
        stack.enter_context(
            patched(
                rc, "_bigraph_is_pseudo_laman", track_pseudo_laman(pseudo_laman_stats)
            )
        )
        stats.append(pseudo_laman_stats)
        return measurements_to_dataframe(
            measure_graph_function(graphs, rc.number_of_realizations, stats)
        )
