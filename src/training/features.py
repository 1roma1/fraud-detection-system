import polars as pl

NIGHT_START = 22
NIGHT_END = 6

WINDOWS = {"1h": 60, "24h": 1440, "7d": 10_080, "30d": 43_200}
ENTITIES = {"card": ["user", "card"], "user": ["user"]}


def add_amount_features(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Add amount features, keeping the original columns."""
    return df.with_columns(
        pl.col("amount").alias("amount").cast(pl.Float32),
        pl.col("amount").abs().alias("amount_abs").cast(pl.Float32),
        pl.col("amount").abs().log1p().alias("amount_log").cast(pl.Float32),
        (pl.col("amount") < 0).cast(pl.Int8).alias("is_refund"),
        (pl.col("amount") == 0).cast(pl.Int8).alias("is_zero_amount"),
    )


def build_timestamp() -> pl.Expr:
    """Combine Year, Month, Day and Time ('HH:MM') into a naive datetime.

    Nulls stay null. Invalid dates or times raise.
    """
    time = pl.col("time").str.strptime(pl.Time, "%H:%M", strict=True)
    return pl.datetime(
        pl.col("year"),
        pl.col("month"),
        pl.col("day"),
        time.dt.hour(),
        time.dt.minute(),
    )


def add_datetime_features(
    df: pl.DataFrame | pl.LazyFrame,
    night_start: int = NIGHT_START,
    night_end: int = NIGHT_END,
) -> pl.DataFrame | pl.LazyFrame:
    """Add timestamp and calendar features. The night window wraps past midnight."""
    if not 0 <= night_end < night_start <= 23:
        raise ValueError("expected 0 <= night_end < night_start <= 23")

    ts = pl.col("timestamp")
    hour = ts.dt.hour()
    return df.with_columns(build_timestamp().alias("timestamp")).with_columns(
        ts.dt.month().alias("month"),
        hour.alias("hour"),
        ts.dt.weekday().alias("day_of_week"),  # Monday=1 ... Sunday=7
        (ts.dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        ((hour >= night_start) | (hour < night_end)).cast(pl.Int8).alias("is_night"),
    )


def velocity_exprs(windows: dict[str, int]) -> list[pl.Expr]:
    exprs = []
    for entity, keys in ENTITIES.items():
        for name, minutes in windows.items():
            kw = {"window_size": f"{minutes}m59s", "closed": "left"}
            prefix = f"{entity}_{{}}_{name}"
            exprs += [
                pl.col("_one")
                .rolling_sum_by("_order", **kw)
                .over(keys)
                .fill_null(0)
                .alias(prefix.format("count")),
                pl.col("amount")
                .rolling_sum_by("_order", **kw)
                .over(keys)
                .fill_null(0)
                .cast(pl.Float32)
                .alias(prefix.format("sum")),
                pl.col("amount")
                .rolling_mean_by("_order", **kw)
                .over(keys)
                .cast(pl.Float32)
                .alias(prefix.format("mean")),
            ]
    return exprs


def add_velocity_features(
    df: pl.DataFrame | pl.LazyFrame, windows: dict[str, int] = WINDOWS
) -> pl.DataFrame | pl.LazyFrame:
    """Add <card|user>_<count|sum|mean>_<window>. Keeps the input row order.

    An empty window gives count 0, sum 0 and a null mean.
    """
    return (
        df.with_row_index("_row")
        .sort("timestamp", "_row")
        .with_columns(
            (
                pl.col("timestamp").cast(pl.Datetime("us"))
                + pl.duration(
                    microseconds=pl.int_range(pl.len()).over("user", "timestamp")
                )
            ).alias("_order"),
            pl.lit(1, dtype=pl.UInt32).alias("_one"),
        )
        .with_columns(velocity_exprs(windows))
        .sort("_row")
        .drop("_row", "_order", "_one")
    )


def create_features(df: pl.DataFrame) -> pl.DataFrame:
    df = add_amount_features(df)
    df = add_datetime_features(df)
    df = add_velocity_features(df)

    return df[
        "user",
        "card",
        "amount",
        "amount_abs",
        "amount_log",
        "is_refund",
        "is_zero_amount",
        "timestamp",
        "month",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_night",
        "card_count_1h",
        "card_sum_1h",
        "card_mean_1h",
        "card_count_24h",
        "card_sum_24h",
        "card_mean_24h",
        "card_count_7d",
        "card_sum_7d",
        "card_mean_7d",
        "card_count_30d",
        "card_sum_30d",
        "card_mean_30d",
        "user_count_1h",
        "user_sum_1h",
        "user_mean_1h",
        "user_count_24h",
        "user_sum_24h",
        "user_mean_24h",
        "user_count_7d",
        "user_sum_7d",
        "user_mean_7d",
        "user_count_30d",
        "user_sum_30d",
        "user_mean_30d",
        "is_fraud",
    ]
