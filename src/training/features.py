import polars as pl


def create_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        (df["user"].cast(pl.String) + "_" + df["card"].cast(pl.String)).alias(
            "card_id"
        ),
        pl.from_epoch("timestamp", time_unit="ms").dt.date().alias("date"),
        pl.from_epoch("timestamp", time_unit="ms")
        .dt.replace_time_zone("UTC")
        .alias("event_timestamp"),
    )

    prev_day_stats = (
        df.group_by("card_id", "date")
        .agg(pl.col("amount").sum().alias("prev_calendar_day_sum"))
        .with_columns(pl.col("date") + pl.duration(days=1))
    )

    df = df.join(prev_day_stats, on=["card_id", "date"], how="left")
    df = df.with_columns(pl.col("prev_calendar_day_sum").fill_null(0))

    return df[
        "event_timestamp",
        "card_id",
        "user",
        "card",
        "amount",
        "prev_calendar_day_sum",
        "is_fraud",
    ]
