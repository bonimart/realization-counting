import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Impact of memoization on $\text{Plane}_\#$

    Three strategies are compared on the same graphs, processed in the same order:

    - **no memo**: plain recursion,
    - **memo**: one cache per top-level `number_of_realizations` call, cleared before each graph,
    - **compound memo**: one cache shared by all calls, so later graphs reuse sub-bigraphs met in earlier graphs.

    Cache keys are canonical certificates of the bigraph, so isomorphic sub-bigraphs share an entry.
    `calls` counts every recursive invocation (hits included), and `cache_misses` counts the ones that actually computed something.
    """)


@app.cell
def _():
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    return Path, alt, mo, pl


@app.cell
def _(pl):
    STRATEGIES = {
        "no memo": "./data/no-memo.csv",
        "memo": "./data/memo.csv",
        "compound memo": "./data/compound-memo.csv",
    }
    ORDER = list(STRATEGIES)
    # first three slots of the validated categorical palette
    COLORS = ["#257de0", "#f47230", "#00b894"]

    def load(path: str, strategy: str) -> pl.DataFrame:
        df = pl.read_csv(path).with_row_index("order")
        if "cache_misses" not in df.columns:
            # without a cache every call does real work
            df = df.with_columns(
                cache_hits=pl.lit(0, pl.Int64), cache_misses=pl.col("calls")
            )
        return df.with_columns(
            strategy=pl.lit(strategy),
            # graph_id is the upper-triangle adjacency bitmask; Laman graphs have 2n-3 edges
            n=((pl.col("graph_id").bitwise_count_ones() + 3) // 2).cast(pl.Int64),
        ).select(
            "order",
            "graph_id",
            "n",
            "strategy",
            "function_result",
            "execution_time_ms",
            "calls",
            "weighted",
            "cache_hits",
            "cache_misses",
        )

    df = pl.concat(load(path, name) for name, path in STRATEGIES.items())
    df
    return COLORS, ORDER, df, load


@app.cell(hide_code=True)
def _(df, mo, pl):
    _check = df.group_by("order").agg(
        pl.col("graph_id").n_unique().alias("ids"),
        pl.col("function_result").n_unique().alias("results"),
    )
    _bad_order = _check.filter(pl.col("ids") > 1).height
    _bad_result = _check.filter(pl.col("results") > 1).height
    mo.callout(
        mo.md(
            "All strategies processed the same graphs in the same order and returned the same counts."
            if not (_bad_order or _bad_result)
            else f"**Mismatch:** {_bad_order} rows with differing graph order, "
            f"{_bad_result} rows with differing realization counts."
        ),
        kind="success" if not (_bad_order or _bad_result) else "danger",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Totals
    """)


@app.cell
def _(ORDER, df, pl):
    summary = (
        df.group_by("strategy")
        .agg(
            graphs=pl.len(),
            total_time_s=pl.col("execution_time_ms").sum() / 1000,
            calls=pl.col("calls").sum(),
            computed_calls=pl.col("cache_misses").sum(),
            hit_rate=pl.col("cache_hits").sum() / pl.col("calls").sum(),
        )
        .with_columns(
            speedup=pl.col("total_time_s")
            .filter(pl.col("strategy") == "no memo")
            .first()
            / pl.col("total_time_s"),
            work_reduction=pl.col("computed_calls")
            .filter(pl.col("strategy") == "no memo")
            .first()
            / pl.col("computed_calls"),
            time_per_computed_call_us=pl.col("total_time_s")
            * 1e6
            / pl.col("computed_calls"),
        )
        .sort(pl.col("strategy").replace_strict(ORDER, range(len(ORDER))))
    )
    summary
    return (summary,)


@app.cell(hide_code=True)
def _(mo, summary):
    _rows = {r["strategy"]: r for r in summary.iter_rows(named=True)}
    mo.hstack(
        [
            mo.stat(
                value=f"{_rows[s]['speedup']:.2f}×",
                label=f"{s}: total speedup",
                caption=f"{_rows[s]['total_time_s']:.0f} s total, "
                f"{_rows[s]['work_reduction']:.1f}× fewer computed calls",
            )
            for s in ("memo", "compound memo")
        ],
        justify="start",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Fewer computed calls do not translate 1:1 into time: every call (hits included) pays for computing the certificate key,
    and the calls that are avoided tend to be the cheap, small ones near the leaves.
    The last column of the table (time per computed call) shows how much more each remaining call costs.

    ## Work vs. time per graph

    Each point is one graph; the x axis is the strategy's value relative to **no memo** (below 1 = better).
    """)


@app.cell
def _(COLORS, ORDER, alt, df, pl):
    _base = df.filter(pl.col("strategy") == "no memo").select(
        "order",
        base_time=pl.col("execution_time_ms"),
        base_calls=pl.col("calls"),
    )
    ratios = (
        df.filter(pl.col("strategy") != "no memo")
        .join(_base, on="order")
        .with_columns(
            time_ratio=pl.col("execution_time_ms") / pl.col("base_time"),
            work_ratio=pl.col("cache_misses") / pl.col("base_calls"),
        )
    )

    _color = alt.Color(
        "strategy:N",
        scale=alt.Scale(domain=ORDER, range=COLORS),
        legend=alt.Legend(title=None, orient="top"),
    )
    _tooltip = [
        "graph_id:N",
        "n:O",
        "strategy:N",
        alt.Tooltip("time_ratio:Q", format=".2f"),
        alt.Tooltip("work_ratio:Q", format=".2f"),
        alt.Tooltip("execution_time_ms:Q", format=".1f"),
        alt.Tooltip("base_time:Q", format=".1f", title="no memo time [ms]"),
    ]
    _points = (
        alt.Chart(ratios)
        .mark_circle(size=40, opacity=0.6)
        .encode(
            x=alt.X("work_ratio:Q", title="computed calls / no-memo calls"),
            y=alt.Y("time_ratio:Q", title="time / no-memo time"),
            color=_color,
            tooltip=_tooltip,
        )
    )
    _one = (
        alt.Chart(pl.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[4, 4], color="#9c9c9c")
        .encode(y="y:Q")
    )
    (_one + _points).properties(width="container", height=600).interactive()
    return (ratios,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Speedup by graph size

    Median speedup over **no memo** per number of nodes (graphs with fewer nodes are rare in this dataset, see `graphs`).
    """)


@app.cell
def _(ratios, pl):
    by_n = (
        ratios.group_by("n", "strategy")
        .agg(
            graphs=pl.len(),
            median_speedup=(1 / pl.col("time_ratio")).median(),
            total_speedup=pl.col("base_time").sum() / pl.col("execution_time_ms").sum(),
            median_work_reduction=(1 / pl.col("work_ratio")).median(),
        )
        .sort("n", "strategy")
    )
    by_n


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Speedup distribution
    """)


@app.cell
def _(COLORS, ORDER, alt, ratios, pl):
    alt.Chart(ratios.with_columns(speedup=1 / pl.col("time_ratio"))).mark_bar(
        opacity=0.6, cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        x=alt.X("speedup:Q", bin=alt.Bin(maxbins=40), title="speedup over no memo"),
        y=alt.Y("count():Q", stack=None, title="graphs"),
        color=alt.Color(
            "strategy:N",
            scale=alt.Scale(domain=ORDER, range=COLORS),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=["strategy:N", "count():Q"],
    ).properties(width="container", height=450)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cache warm-up of compound memoization

    With a shared cache, the hit rate should rise as more graphs have been processed.
    The plot shows the per-graph hit rate (`cache_hits / calls`) in processing order, smoothed with a rolling mean.
    """)


@app.cell
def _(mo):
    window = mo.ui.slider(
        1, 50, value=15, label="rolling window (graphs)", show_value=True
    )
    window
    return (window,)


@app.cell
def _(COLORS, ORDER, alt, df, pl, window):
    _hits = (
        df.filter(pl.col("strategy") != "no memo")
        .sort("strategy", "order")
        .with_columns(hit_rate=pl.col("cache_hits") / pl.col("calls"))
        .with_columns(
            rolling_hit_rate=pl.col("hit_rate")
            .rolling_mean(window.value, min_samples=1)
            .over("strategy")
        )
    )
    alt.Chart(_hits).mark_line(strokeWidth=2).encode(
        x=alt.X("order:Q", title="graph index (processing order)"),
        y=alt.Y(
            "rolling_hit_rate:Q", title="cache hit rate", axis=alt.Axis(format="%")
        ),
        color=alt.Color(
            "strategy:N",
            scale=alt.Scale(domain=ORDER, range=COLORS),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            "order:Q",
            "graph_id:N",
            "n:O",
            "strategy:N",
            alt.Tooltip("hit_rate:Q", format=".1%"),
            alt.Tooltip("rolling_hit_rate:Q", format=".1%"),
        ],
    ).properties(width="container", height=450).interactive()


@app.cell
def _(COLORS, ORDER, alt, df, pl):
    _cum = df.sort("strategy", "order").with_columns(
        cumulative_time_s=pl.col("execution_time_ms").cum_sum().over("strategy") / 1000
    )
    alt.Chart(_cum).mark_line(strokeWidth=2).encode(
        x=alt.X("order:Q", title="graph index (processing order)"),
        y=alt.Y("cumulative_time_s:Q", title="cumulative time [s]"),
        color=alt.Color(
            "strategy:N",
            scale=alt.Scale(domain=ORDER, range=COLORS),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            "order:Q",
            "strategy:N",
            alt.Tooltip("cumulative_time_s:Q", format=".1f"),
        ],
    ).properties(width="container", height=450, title="Cumulative execution time")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compound memoization on graphs with up to 10 nodes

    If `data/compound-memo-10.csv` and a matching non-memoized baseline exist, compare them on the larger set.
    """)


@app.cell
def _(Path, load, mo, pl):
    _files = {
        "no memo": Path("./data/max_nodes=10,selector=first,shuffle=false.csv"),
        "compound memo": Path("./data/compound-memo-10.csv"),
    }
    _missing = [str(p) for p in _files.values() if not p.exists()]
    mo.stop(
        bool(_missing),
        mo.callout(mo.md(f"Missing: {', '.join(_missing)}"), kind="warn"),
    )
    df10 = pl.concat(load(str(p), name) for name, p in _files.items())
    summary10 = (
        df10.group_by("strategy", "n")
        .agg(
            graphs=pl.len(),
            total_time_s=pl.col("execution_time_ms").sum() / 1000,
            computed_calls=pl.col("cache_misses").sum(),
        )
        .pivot(
            on="strategy",
            index=["n", "graphs"],
            values=["total_time_s", "computed_calls"],
        )
        .with_columns(
            speedup=pl.col("total_time_s_no memo")
            / pl.col("total_time_s_compound memo"),
            work_reduction=pl.col("computed_calls_no memo")
            / pl.col("computed_calls_compound memo"),
        )
        .sort("n")
    )
    summary10


if __name__ == "__main__":
    app.run()
