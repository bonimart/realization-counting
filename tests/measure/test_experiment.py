import pyrigi.graph._rigidity.realization_counting as rc
from pyrigi import graphDB

from realization_counting.measure.experiment import measure_realization_counting


def test_helpers_tracked():
    graph = graphDB.ThreePrism()
    row = measure_realization_counting([graph]).row(0, named=True)

    assert row["function_result"] == rc.number_of_realizations(graph)
    assert row["contract_delete_calls"] > 0
    assert row["delete_contract_calls"] > 0
    assert 0 < row["pseudo_laman_passed"] <= row["pseudo_laman_calls"]
