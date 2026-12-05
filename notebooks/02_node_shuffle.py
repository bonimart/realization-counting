import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import polars as pl

    return Path, pl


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
    return (df,)


@app.cell
def _(df, pl):
    df.group_by(["selector", "is_shuffled"]).agg(
        pl.col("execution_time_ms").sum(),
        pl.col("calls").sum(),
        pl.col("weighted").sum(),
    ).sort(["selector", "is_shuffled"])


@app.cell
def _(df, pl):
    df.group_by(["selector"]).agg(
        (
            pl.col("calls").filter(pl.col("is_shuffled") == False)
            - pl.col("calls").filter(pl.col("is_shuffled") == True)
        ).mean()
    )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
