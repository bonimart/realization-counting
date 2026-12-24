import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    return Path, alt, mo, pl


@app.cell
def _(Path, mo):
    DATA_DIR = Path("./data/biedge_shuffle/")

    def file_params(file):
        return dict(item.split("=", 1) for item in file.stem.split(","))

    _available = sorted(
        {int(file_params(f)["node_count"]) for f in DATA_DIR.glob("node_count=*.csv")}
    )
    n_dropdown = mo.ui.dropdown(
        options=[str(v) for v in _available],
        value=str(9 if 9 in _available else _available[-1]),
        label="Node count: ",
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
                pl.lit(file_params(file)["shuffle"]).alias("shuffle"),
            )
            for file in sorted(DATA_DIR.glob(f"node_count={n},*.csv"))
        ),
        how="diagonal_relaxed",
    )
    df.with_columns(pl.selectors.float().round(2))
    return df, n


@app.cell
def _(df, pl):
    _cols = ["execution_time_ms", "calls", "weighted"]
    _keys = ["selector", "graph_id"]
    # each ordered run is paired with the mean over all shuffle seeds of the same graph
    paired = (
        df.filter(pl.col("shuffle") == "false")
        .select(*_keys, *_cols)
        .join(
            df.filter(pl.col("shuffle") != "false")
            .group_by(_keys)
            .agg(pl.col(_cols).mean()),
            on=_keys,
            suffix="_shuffled",
            validate="1:1",
        )
        .with_columns(
            calls_ratio=pl.col("calls_shuffled") / pl.col("calls"),
            weighted_ratio=pl.col("weighted_shuffled") / pl.col("weighted"),
            time_ratio=pl.col("execution_time_ms_shuffled")
            / pl.col("execution_time_ms"),
        )
    )
    return (paired,)


@app.cell
def _(alt, df, n, pl):
    metrics = {
        "calls": "calls",
        "weighted": "weighted",
        "execution_time_ms": "measurement time [ms]",
    }
    _keys = ["selector", "shuffled"]
    # median over graphs for each seed, then mean (and min/max) over the seeds
    totals = (
        df.with_columns(shuffled=pl.col("shuffle") != "false")
        .group_by([*_keys, "shuffle"])
        .agg(pl.col(list(metrics)).median())
        .unpivot(index=[*_keys, "shuffle"], variable_name="metric")
        .group_by([*_keys, "metric"])
        .agg(
            value=pl.col("value").mean(),
            low=pl.col("value").min(),
            high=pl.col("value").max(),
            runs=pl.len(),
        )
        .with_columns(
            pl.col("metric").replace_strict(metrics),
            variant=pl.when("shuffled")
            .then(pl.lit("shuffled (seed mean)"))
            .otherwise(pl.lit("ordered")),
        )
        .sort([*_keys, "metric"])
    )

    n_selectors = totals["selector"].n_unique()
    variant_colors = {
        "ordered": "#3182bd",
        "shuffled (seed mean)": "#e6550d",
    }

    def metric_row(metric, show_header):
        data = totals.filter(pl.col("metric") == metric)
        base = alt.Chart(data).encode(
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
                "variant:N",
                sort=list(variant_colors),
                scale=alt.Scale(paddingInner=0.25, paddingOuter=0.3),
            ),
        )
        bars = base.mark_bar().encode(
            y=alt.Y(
                "value:Q",
                title=metric,
                scale=alt.Scale(domainMax=data["high"].max() * 1.15),
            ),
            color=alt.Color(
                "variant:N",
                title="variant",
                scale=alt.Scale(
                    domain=list(variant_colors), range=list(variant_colors.values())
                ),
                legend=alt.Legend(labelLimit=300),
            ),
            tooltip=[
                "selector:N",
                "variant:N",
                alt.Tooltip("value:Q", format=".1f"),
                alt.Tooltip("low:Q", title="lowest seed", format=".1f"),
                alt.Tooltip("high:Q", title="highest seed", format=".1f"),
                alt.Tooltip("runs:Q", title="runs averaged"),
            ],
        )
        seed_range = (
            base.transform_filter("datum.shuffled")
            .mark_rule(color="#333333")
            .encode(y="low:Q", y2="high:Q")
        )
        labels = base.mark_text(baseline="bottom", dy=-2).encode(
            y="high:Q", text=alt.Text("value:Q", format=".0f")
        )
        return (bars + seed_range + labels).properties(
            width=300 * n_selectors, height=150
        )

    alt.vconcat(
        *(metric_row(m, i == 0) for i, m in enumerate(metrics.values())),
        title=alt.Title(
            "Biedge shuffle: median graph per selector",
            subtitle=f"node_count={n}; shuffled bars are means over seeds, lines span the lowest to highest seed",
            anchor="start",
            fontSize=16,
        ),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Do `first` and `last` perform the same after shuffling?

    Both selectors are compared on the same graph and the same shuffle seed.
    If biedge order is the only thing separating them, the last / first ratios should be close to 1 for every seed, but not for `shuffle=false`.
    """)


@app.cell
def _(df, pl):
    _cols = ["calls", "weighted", "execution_time_ms"]
    _keys = ["shuffle", "graph_id"]
    df.filter(pl.col("selector") == "first").select(*_keys, *_cols).join(
        df.filter(pl.col("selector") == "last").select(*_keys, *_cols),
        on=_keys,
        suffix="_last",
        validate="1:1",
    ).group_by("shuffle").agg(
        graphs=pl.len(),
        calls_median_first=pl.col("calls").median(),
        calls_median_last=pl.col("calls_last").median(),
        calls_ratio_median=(pl.col("calls_last") / pl.col("calls")).median(),
        weighted_ratio_median=(pl.col("weighted_last") / pl.col("weighted")).median(),
        time_ratio_median=(
            pl.col("execution_time_ms_last") / pl.col("execution_time_ms")
        ).median(),
        total_calls_ratio=pl.col("calls_last").sum() / pl.col("calls").sum(),
    ).sort("shuffle", descending=True).with_columns(pl.selectors.float().round(2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-graph effect of shuffling

    Means hide how much individual graphs move. Every graph is paired with the mean of its own shuffled runs (same `graph_id` and selector).
    Call counts are deterministic, so their ratios show the effect of the initial biedge order without timing noise.

    Note: averaging over the shuffle seeds narrows the spread compared to a single shuffled run.
    The `random` selector ignores biedge order, so its spread is a baseline for pure selection randomness.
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
    ).sort("selector").with_columns(pl.selectors.float().round(2))


@app.cell
def _(alt, paired):
    _tooltip = [
        "graph_id:N",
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
            x=alt.X("calls:Q", title="calls (ordered)"),
            y=alt.Y(
                "calls_shuffled:Q",
                title="calls (shuffled, seed mean)",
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
            subtitle="points on the dashed diagonal are unaffected by the biedge order",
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
        ),
        tooltip=["selector:N"],
    ).properties(
        width="container",
        height=450,
        title=alt.Title(
            "Spread of the shuffle effect per selector",
            subtitle="whiskers span min to max; 1 = no change",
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
    ).sort("selector").with_columns(pl.selectors.float().round(2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Average time per 1,000 recursion calls [ms]

    Total time divided by total recursion calls, over all graphs (and all seeds for the shuffled runs).
    With the original biedge order, the cost of a call depends on the selector: `first` makes fewer but more expensive calls, `last` more but cheaper ones.
    After shuffling, a call costs about the same for every selector.
    """)


@app.cell
def _(df, pl):
    df.group_by("selector").agg(
        (
            1_000
            * pl.col("execution_time_ms").filter(_runs).sum()
            / pl.col("calls").filter(_runs).sum()
        ).alias(_name)
        for _name, _runs in {
            "ordered": pl.col("shuffle") == "false",
            "shuffled": pl.col("shuffle") != "false",
        }.items()
    ).sort("selector").with_columns(pl.selectors.float().round(0))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Which calls explain the time?

    Each recursion call that does not exit early loops over the subsets of the remaining biedges, running contract/delete and pseudo-Laman checks on them.
    The loop grows exponentially with the number of biedges, so recursion calls can differ greatly in cost.

    The table shows median per-graph ratios next to how well each metric predicts time ($R^2$ of a linear fit over all runs).
    A metric that explains time should have the same ratios as `time` and a high $R^2$.
    Contract/delete counts sum both helpers (`contract_delete` and `delete_contract`); "weighted" means weighted by the number of biedges.

    Note: contract/delete and pseudo-Laman calls come from the same loop, so these totals cannot tell which of the two costs the time.
    Timings also include the overhead of the call counters.
    """)


@app.cell
def _(df, pl):
    work_metrics = {
        "time": pl.col("execution_time_ms"),
        "recursion calls": pl.col("calls"),
        "recursion, weighted": pl.col("weighted"),
        "contract/delete calls": pl.col("contract_delete_calls")
        + pl.col("delete_contract_calls"),
        "contract/delete, weighted": pl.col("contract_delete_weighted")
        + pl.col("delete_contract_weighted"),
        "pseudo-Laman calls": pl.col("pseudo_laman_calls"),
        "pseudo-Laman, weighted": pl.col("pseudo_laman_weighted"),
    }
    _long = df.select(
        "selector",
        "shuffle",
        "graph_id",
        time_ms="execution_time_ms",
        **work_metrics,
    ).unpivot(
        index=["selector", "shuffle", "graph_id", "time_ms"], variable_name="metric"
    )
    _ordered = _long.filter(pl.col("shuffle") == "false")
    _keys = ["selector", "graph_id", "metric"]
    # shuffled / ordered, with the shuffled value averaged over the seeds
    work_ratios = (
        _ordered.select(*_keys, "value")
        .join(
            _long.filter(pl.col("shuffle") != "false")
            .group_by(_keys)
            .agg(pl.col("value").mean()),
            on=_keys,
            suffix="_shuffled",
            validate="1:1",
        )
        .select(*_keys, ratio=pl.col("value_shuffled") / pl.col("value"))
    )
    _shuffle_effect = work_ratios.group_by("metric").agg(
        pl.col("ratio")
        .filter(pl.col("selector") == _selector)
        .median()
        .alias(f"{_selector}: shuffled / ordered")
        for _selector in ["first", "last", "random"]
    )
    _last_vs_first = (
        _ordered.filter(pl.col("selector") == "first")
        .join(
            _ordered.filter(pl.col("selector") == "last"),
            on=["graph_id", "metric"],
            suffix="_last",
            validate="1:1",
        )
        .group_by("metric")
        .agg(
            (pl.col("value_last") / pl.col("value"))
            .median()
            .alias("ordered: last / first")
        )
    )
    _fit = _long.group_by("metric").agg(
        (pl.corr("value", "time_ms") ** 2).alias("R² with time")
    )
    pl.DataFrame({"metric": list(work_metrics)}).join(
        _shuffle_effect, on="metric", maintain_order="left"
    ).join(_last_vs_first, on="metric", maintain_order="left").join(
        _fit, on="metric", maintain_order="left"
    ).with_columns(
        # R² needs a third decimal to tell the best metrics apart
        pl.selectors.float().exclude("R² with time").round(2),
        pl.col("R² with time").round(3),
    )
    return work_metrics, work_ratios


@app.cell
def _(alt, pl, work_metrics, work_ratios):
    _data = work_ratios.filter(pl.col("metric") != "time").join(
        work_ratios.filter(pl.col("metric") == "time").select(
            "selector", "graph_id", time_ratio="ratio"
        ),
        on=["selector", "graph_id"],
    )
    _points = (
        alt.Chart()
        .mark_circle(size=40, opacity=0.5)
        .encode(
            x=alt.X(
                "ratio:Q",
                title="shuffled / ordered metric",
                scale=alt.Scale(type="log"),
            ),
            y=alt.Y(
                "time_ratio:Q",
                title="shuffled / ordered time",
                scale=alt.Scale(type="log"),
            ),
            color=alt.Color("selector:N"),
            tooltip=[
                "graph_id:N",
                "selector:N",
                alt.Tooltip("ratio:Q", format=".2f"),
                alt.Tooltip("time_ratio:Q", format=".2f"),
            ],
        )
    )
    _diagonal = (
        alt.Chart()
        .mark_line(strokeDash=[4, 4], color="#9c9c9c")
        .encode(x="ratio:Q", y="ratio:Q")
    )
    alt.layer(_diagonal, _points, data=_data).properties(width=300, height=300).facet(
        facet=alt.Facet(
            "metric:N",
            title=None,
            sort=[m for m in work_metrics if m != "time"],
        ),
        columns=2,
    ).properties(
        title=alt.Title(
            "Shuffle effect on each metric vs. on time",
            subtitle="one point per graph and selector; on the dashed diagonal, time changes exactly as much as the metric",
            anchor="start",
            fontSize=16,
        )
    )


if __name__ == "__main__":
    app.run()
