import typing
from dataclasses import dataclass

import polars as pl

from realization_counting.measure.tracking import Stats


@dataclass
class GraphMeasurement[S: Stats]:
    graph_id: int
    function_result: typing.Any
    execution_time_ms: float
    recursion_stats: list[S]

    def to_dict(self) -> dict:
        return {
            "graph_id": self.graph_id,
            "function_result": self.function_result,
            "execution_time_ms": self.execution_time_ms,
            **{k: v for s in self.recursion_stats for k, v in vars(s).items()},
        }


def measurements_to_dataframe(measurements: list[GraphMeasurement]) -> pl.DataFrame:
    return pl.DataFrame([measurement.to_dict() for measurement in measurements])
