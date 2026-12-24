import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Structure of the minimally rigid graph dataset

    Experiments only measure graphs without a 0-extension (minimum degree above 2), so these are reported separately from the full dataset.
    """)


@app.cell
def _():

    import marimo as mo
    import polars as pl

    from realization_counting.measure.preprocess import has_no_zero_extension
    from realization_counting.min_rigid_graphs.load import read_min_rigid_graphs

    return has_no_zero_extension, mo, pl, read_min_rigid_graphs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Are nodes sorted by degree?

    Share of graphs whose node labels are in ascending order of degree.
    """)


@app.cell
def _(has_no_zero_extension, pl, read_min_rigid_graphs):
    def _is_degree_sorted(graph):
        degrees = [graph.degree(v) for v in sorted(graph.nodes)]
        return degrees == sorted(degrees)

    # node counts above 9 have too many graphs to check quickly
    degree_order = pl.DataFrame(
        {
            "nodes": graph.number_of_nodes(),
            "measured": has_no_zero_extension(graph),
            "sorted": _is_degree_sorted(graph),
        }
        for graph in read_min_rigid_graphs(min_node_count=6, max_node_count=9)
    )
    degree_order.group_by("nodes").agg(
        graphs=pl.len(),
        sorted_share=pl.col("sorted").mean(),
        graphs_without_0_extension=pl.col("measured").sum(),
        sorted_share_without_0_extension=pl.col("sorted")
        .filter(pl.col("measured"))
        .mean(),
    ).sort("nodes")


if __name__ == "__main__":
    app.run()
