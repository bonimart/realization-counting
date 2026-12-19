import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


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
def _(Path, mo):
    DATA_DIR = Path("./data/node_shuffle/")

    def file_params(file):
        return dict(item.split("=", 1) for item in file.stem.split(","))

    _available = sorted(
        {int(file_params(f)["max_nodes"]) for f in DATA_DIR.glob("max_nodes=*.csv")}
    )
    n_dropdown = mo.ui.dropdown(
        options=[str(v) for v in _available],
        value=str(9 if 9 in _available else _available[-1]),
        label="Maximum number of nodes: ",
    )
    n_dropdown
    return DATA_DIR, file_params, n_dropdown


@app.cell
def _(DATA_DIR, file_params, n_dropdown, pl):
    n = int(n_dropdown.value)
    df = pl.concat(
        (
            pl.read_csv(file).with_columns(
                pl.lit(file_params(file)["selector"]).alias("selector"),
                pl.lit(file_params(file)["shuffle"]).alias("is_shuffled"),
            )
            for file in sorted(DATA_DIR.glob(f"max_nodes={n},*.csv"))
        ),
        how="diagonal_relaxed",
    ).with_columns(
        # graph_id is the upper-triangle adjacency bitmask; Laman graphs have 2n-3 edges
        nodes=((pl.col("graph_id").bitwise_count_ones() + 3) // 2).cast(pl.Int64)
    )
    df
    return df, n


@app.cell
def _(df, pl):
    _cols = ["function_result", "execution_time_ms", "calls", "weighted"]
    paired = (
        df.filter(pl.col("is_shuffled") == "false")
        .select("selector", "graph_id", "nodes", *_cols)
        .join(
            df.filter(pl.col("is_shuffled") == "true").select(
                "selector", "graph_id", *_cols
            ),
            on=["selector", "graph_id"],
            suffix="_shuffled",
        )
        .with_columns(
            calls_ratio=pl.col("calls_shuffled") / pl.col("calls"),
            weighted_ratio=pl.col("weighted_shuffled") / pl.col("weighted"),
            time_ratio=pl.col("execution_time_ms_shuffled")
            / pl.col("execution_time_ms"),
        )
    )
    return (paired,)


@app.cell(hide_code=True)
def _(df, mo, paired, pl):
    _expected = df.filter(pl.col("is_shuffled") == "false").height
    _mismatch = paired.filter(
        pl.col("function_result") != pl.col("function_result_shuffled")
    )
    _unpaired = _expected - paired.height
    _ok = _mismatch.is_empty() and _unpaired == 0
    mo.callout(
        mo.md(
            f"All {paired.height} (selector, graph) pairs return the same number of realizations "
            "with and without node shuffling."
            if _ok
            else f"**{_mismatch.height}** pairs return different realization counts after shuffling, "
            f"and **{_unpaired}** ordered runs have no shuffled counterpart."
        ),
        kind="success" if _ok else "danger",
    )


@app.cell
def _(alt, df, n, pl):
    metrics = {
        "calls": "calls",
        "weighted": "weighted",
        "execution_time_ms": "measurement time [ms]",
    }
    totals = (
        df.filter(pl.col("nodes") == 9)
        .group_by(["selector", "is_shuffled"])
        .agg(pl.col(list(metrics)).median())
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
        return (bars + labels).properties(width=300 * n_selectors, height=150)

    alt.vconcat(
        *(metric_row(m, i == 0) for i, m in enumerate(metrics.values())),
        title=alt.Title(
            "Node shuffle: means per selector",
            subtitle=f"max_nodes={n}",
            anchor="start",
            fontSize=16,
        ),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-graph effect of shuffling

    Means hide how much individual graphs move. Every graph is paired with its own shuffled run (same `graph_id`, same selector).
    Call counts are deterministic, so their ratios show the effect of node labels without timing noise.

    Note: the shuffle uses a single fixed seed, so each graph has only one shuffled sample.
    """)


@app.cell
def _(paired, pl):
    paired.group_by("selector").agg(
        graphs=pl.len(),
        calls_changed=(pl.col("calls") != pl.col("calls_shuffled")).mean(),
        calls_ratio_min=pl.col("calls_ratio").min(),
        calls_ratio_median=pl.col("calls_ratio").median(),
        calls_ratio_max=pl.col("calls_ratio").max(),
        calls_ratio_p10=pl.col("calls_ratio").quantile(0.1),
        calls_ratio_p90=pl.col("calls_ratio").quantile(0.9),
        time_ratio_median=pl.col("time_ratio").median(),
        total_time_ratio=pl.col("execution_time_ms_shuffled").sum()
        / pl.col("execution_time_ms").sum(),
    ).sort("selector")


@app.cell
def _(alt, paired):
    _tooltip = [
        "graph_id:N",
        "nodes:O",
        "selector:N",
        "calls:Q",
        "calls_shuffled:Q",
        alt.Tooltip("calls_ratio:Q", format=".2f"),
        alt.Tooltip("time_ratio:Q", format=".2f"),
    ]
    _points = (
        alt.Chart()
        .mark_circle(size=60, opacity=0.6, color="#257de0")
        .encode(
            x=alt.X("calls:Q", title="calls (ordered)", scale=alt.Scale(type="log")),
            y=alt.Y(
                "calls_shuffled:Q",
                title="calls (shuffled)",
                scale=alt.Scale(type="log"),
            ),
            tooltip=_tooltip,
        )
    )
    _diagonal = (
        alt.Chart()
        .mark_line(strokeDash=[4, 4], color="#9c9c9c")
        .encode(x="calls:Q", y="calls:Q")
    )
    alt.layer(_diagonal, _points, data=paired).properties(width=420, height=420).facet(
        facet=alt.Facet("selector:N", title=None), columns=4
    ).properties(
        title=alt.Title(
            "Calls per graph: ordered vs. shuffled",
            subtitle="points on the dashed diagonal are unaffected by node labels",
            anchor="start",
            fontSize=16,
        )
    ).interactive()


@app.cell
def _(alt, paired):
    alt.Chart(paired).mark_boxplot(size=40, color="#257de0", extent="min-max").encode(
        x=alt.X("selector:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(
            "calls_ratio:Q",
            title="shuffled / ordered calls",
            scale=alt.Scale(type="log"),
        ),
        tooltip=["selector:N"],
    ).properties(
        width="container",
        height=450,
        title=alt.Title(
            "Spread of the shuffle effect per selector",
            subtitle="whiskers span min to max; log scale, 1 = no change",
            anchor="start",
            fontSize=16,
        ),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Does the call count predict time?

    If execution time followed the number of calls, points would lie on the dashed diagonal.
    Spread along the time axis is partly measurement noise; a flat cloud means time is driven by something other than the number of calls.
    """)


@app.cell
def _(alt, paired):
    _points = (
        alt.Chart()
        .mark_circle(size=60, opacity=0.6, color="#257de0")
        .encode(
            x=alt.X(
                "calls_ratio:Q",
                title="shuffled / ordered calls",
                scale=alt.Scale(type="log"),
            ),
            y=alt.Y(
                "time_ratio:Q",
                title="shuffled / ordered time",
                scale=alt.Scale(type="log"),
            ),
            tooltip=[
                "graph_id:N",
                "nodes:O",
                alt.Tooltip("calls_ratio:Q", format=".2f"),
                alt.Tooltip("time_ratio:Q", format=".2f"),
                alt.Tooltip("execution_time_ms:Q", format=".1f"),
                alt.Tooltip("execution_time_ms_shuffled:Q", format=".1f"),
            ],
        )
    )
    _diagonal = (
        alt.Chart()
        .mark_line(strokeDash=[4, 4], color="#9c9c9c")
        .encode(x="calls_ratio:Q", y="calls_ratio:Q")
    )
    alt.layer(_diagonal, _points, data=paired).properties(width=420, height=420).facet(
        facet=alt.Facet("selector:N", title=None), columns=4
    ).interactive()


@app.cell
def _(paired, pl):
    paired.group_by("selector").agg(
        corr_log_calls_vs_log_time=pl.corr(
            pl.col("calls_ratio").log(), pl.col("time_ratio").log()
        ),
        corr_log_weighted_vs_log_time=pl.corr(
            pl.col("weighted_ratio").log(), pl.col("time_ratio").log()
        ),
    ).sort("selector")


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


if __name__ == "__main__":
    app.run()
