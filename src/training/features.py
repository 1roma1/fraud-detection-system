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
        pl.from_epoch("timestamp", time_unit="ms").dt.hour().alias("hour"),
        (df["use_chip"] == "Chip Transaction").cast(pl.Int32).alias("is_chip"),
        (df["use_chip"] == "Swipe Transaction").cast(pl.Int32).alias("is_swipe"),
        (df["use_chip"] == "Online Transaction").cast(pl.Int32).alias("is_online"),
        (~df["errors"].is_null()).cast(pl.Int32).alias("is_error"),
    )

    prev_1d_stats = (
        df.group_by("card_id", "date")
        .agg(
            pl.col("amount").sum().alias("prev_1d_sum"),
            pl.col("amount").count().alias("prev_1d_cnt"),
        )
        .with_columns(pl.col("date") + pl.duration(days=1))
    )

    df = df.join(prev_1d_stats, on=["card_id", "date"], how="left")
    df = df.with_columns(
        pl.col("prev_1d_sum").fill_null(0),
        pl.col("prev_1d_cnt").fill_null(0),
    )

    return df[
        "event_timestamp",
        "card_id",
        "user",
        "card",
        "hour",
        "is_chip",
        "is_swipe",
        "is_online",
        "amount",
        "prev_1d_sum",
        "prev_1d_cnt",
        "is_fraud",
    ]
