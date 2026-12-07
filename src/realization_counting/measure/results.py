import typing
from dataclasses import dataclass

import polars as pl


@dataclass
class GraphMeasurement:
    graph_id: int
    function_result: typing.Any
    execution_time_ms: float
    recursion_stats: dict[str, typing.Any]

    def to_dict(self) -> dict:
        return {
            "graph_id": self.graph_id,
            "function_result": self.function_result,
            "execution_time_ms": self.execution_time_ms,
            **self.recursion_stats,
        }


def measurements_to_dataframe(measurements: list[GraphMeasurement]) -> pl.DataFrame:
    return pl.DataFrame([measurement.to_dict() for measurement in measurements])
