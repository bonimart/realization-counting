import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import polars as pl
    import pyrigi

    return Path, alt, mo, nx, pl, plt, pyrigi


@app.cell
def _(Path, pl):
    n = 9
    df = pl.DataFrame()
    for file in Path("./data/node_shuffle/").glob(f"max_nodes={n}*"):
        params = dict(item.split("=", 1) for item in file.stem.split(","))
        df_ = pl.read_csv(file).with_columns(
            pl.lit(params["selector"]).alias("selector"),
            pl.lit(params["shuffle"]).alias("is_shuffled"),
        )
        if df.is_empty():
            df = df_
        else:
            df = pl.concat([df, df_])
    df
    return df, n


@app.cell
def _(alt, df, n, pl):
    metrics = {
        "calls": "calls",
        "weighted": "weighted",
        "execution_time_ms": "measurement time [ms]",
    }
    totals = (
        df.group_by(["selector", "is_shuffled"])
        .agg(pl.col(list(metrics)).mean())
        .unpivot(index=["selector", "is_shuffled"], variable_name="metric")
        .with_columns(pl.col("metric").replace_strict(metrics))
    )

    n_selectors = totals["selector"].n_unique()

    def metric_row(metric, show_header):
        base = alt.Chart(totals.filter(pl.col("metric") == metric)).encode(
            x=alt.X(
                "selector:N",
                title=None,
                scale=alt.Scale(paddingInner=0.1, paddingOuter=0.1),
                axis=alt.Axis(
                    orient="top",
                    labels=show_header,
                    ticks=False,
                    domain=False,
                    labelAngle=0,
                    offset=15,
                ),
            ),
            xOffset=alt.XOffset(
                "is_shuffled:N",
                scale=alt.Scale(paddingInner=0.25, paddingOuter=0.3),
            ),
            y=alt.Y(
                "value:Q",
                title=metric,
                scale=alt.Scale(
                    domainMax=totals.filter(pl.col("metric") == metric)["value"].max()
                    * 1.15
                ),
            ),
            color=alt.Color("is_shuffled:N", title="shuffled"),
        )
        bars = base.mark_bar()
        labels = base.mark_text(baseline="bottom", dy=-2).encode(
            text=alt.Text("value:Q", format=".0f")
        )
        return (bars + labels).properties(width=150 * n_selectors, height=140)

    alt.vconcat(
        *(metric_row(m, i == 0) for i, m in enumerate(metrics.values())),
        title=alt.Title(
            "Node shuffle: means per selector",
            subtitle=f"max_nodes={n}",
            anchor="start",
            fontSize=16,
        ),
    )


@app.cell
def _(df, pl):
    hardest = (
        df.group_by("graph_id")
        .agg(pl.col("execution_time_ms").median())
        .sort("execution_time_ms", descending=True)["graph_id"]
        .head(5)
        .to_list()
    )
    return (hardest,)


@app.cell
def _(df, hardest, pl):
    df.filter(pl.col("graph_id").is_in(hardest)).sort(
        ["selector", "is_shuffled"]
    ).select("execution_time_ms", "calls", "weighted").describe()


@app.cell
def _(nx, plt, pyrigi):
    def plot_set(graphs: list[pyrigi.Graph]) -> plt.Figure:
        fig, ax = plt.subplots(ncols=len(graphs), figsize=(10, 2))
        for i, graph in enumerate(graphs):
            print(graph)
            print(graph.degree_sequence())
            pos = nx.spring_layout(graph)
            nx.draw(graph, pos=pos, ax=ax[i], with_labels=True)
        return fig

    return (plot_set,)


@app.cell
def _(hardest, plot_set, pyrigi):
    plot_set([pyrigi.Graph.from_int(x) for x in hardest])


@app.cell
def _(df, n, pl, pyrigi):
    easiest = (
        df.with_columns(
            pl.col("graph_id")
            .map_elements(
                lambda g: pyrigi.Graph.from_int(g).number_of_nodes(),
                return_dtype=pl.Int64,
            )
            .alias("nodes")
        )
        .filter(pl.col("nodes") == n)
        .group_by("graph_id")
        .agg(pl.col("execution_time_ms").median())
        .sort("execution_time_ms")["graph_id"]
        .head(5)
        .to_list()
    )
    df.filter(pl.col("graph_id").is_in(easiest)).sort(
        ["selector", "is_shuffled"]
    ).select("execution_time_ms", "calls", "weighted").describe()
    return (easiest,)


@app.cell
def _(easiest, plot_set, pyrigi):
    plot_set([pyrigi.Graph.from_int(x) for x in easiest])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Looks like graphs are sorted in ascending order by their degree, let's check this.
    """)


@app.cell
def _(df, pl, pyrigi):
    degs = lambda g: pyrigi.Graph.from_int(g).degree_sequence()
    if (
        df["graph_id"]
        .unique()
        .map_elements(
            lambda g: degs(g) == sorted(degs(g)),
            return_dtype=pl.Boolean,
        )
        .all()
    ):
        print("graphs are sorted in ascending order by their degree")
    else:
        print("graphs aren't sorted in ascending order by their degree")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
