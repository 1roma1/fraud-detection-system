import kagglehub
import pandera.polars as pa
import polars as pl
from kagglehub import KaggleDatasetAdapter

SCHEMA = {
    "user": pl.Int64,
    "card": pl.Int64,
    "timestamp": pl.Int64,
    "amount": pl.Float64,
    "use_chip": pl.String,
    "merchant_name": pl.Int64,
    "merchant_city": pl.String,
    "merchant_state": pl.String,
    "zip": pl.Int64,
    "mcc": pl.Int64,
    "is_fraud": pl.Int64,
}


def ingest_data(kaggle_dataset: str, kaggle_file_path: str) -> pl.DataFrame:
    lf = kagglehub.dataset_load(
        KaggleDatasetAdapter.POLARS,
        kaggle_dataset,
        kaggle_file_path,
    )

    return lf.collect()


def preprocess_data(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.rename(lambda column: column.lower().replace(" ", "_").replace("?", ""))
        .with_columns(
            pl.col("is_fraud").replace({"No": 0, "Yes": 1}),
            pl.col("amount")
            .str.replace("$", "", literal=True)
            .cast(pl.Float32)
            .round(2),
            pl.datetime(
                pl.col("year"),
                pl.col("month"),
                pl.col("day"),
                pl.col("time").str.split(":").list.get(0).cast(pl.Int32),
                pl.col("time").str.split(":").list.get(1).cast(pl.Int32),
            )
            .dt.epoch("ms")
            .alias("timestamp"),
        )
        .drop("year", "month", "day", "time")
        .cast(SCHEMA)
    )


def split_data(
    df: pl.DataFrame, test_ratio=0.15, simul_ratio=0.1
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    df_sorted = df.sort(by="timestamp")

    total_rows = len(df_sorted)
    test_size = int(total_rows * test_ratio)
    simul_size = int(total_rows * simul_ratio)
    train_size = total_rows - (test_size + simul_size)

    train_df = df_sorted.slice(0, train_size)
    test_df = df_sorted.slice(train_size, test_size)
    simul_df = df_sorted.slice(train_size + test_size, simul_size)

    return train_df, test_df, simul_df


raw_data_schema = pa.DataFrameSchema(
    {
        "User": pa.Column(int, pa.Check.ge(0)),
        "Card": pa.Column(int, pa.Check.ge(0)),
        "Year": pa.Column(int, pa.Check.between(1990, 2020)),
        "Month": pa.Column(int, pa.Check.between(1, 12)),
        "Day": pa.Column(int, pa.Check.between(1, 31)),
        "Time": pa.Column(str, pa.Check.str_matches(r"^(?:[01]\d|2[0-3]):[0-5]\d$")),
        "Amount": pa.Column(str, pa.Check.str_startswith("$")),
        "Use Chip": pa.Column(str),
        "Merchant Name": pa.Column(int),
        "Merchant City": pa.Column(str),
        "Merchant State": pa.Column(str, nullable=True),
        "Zip": pa.Column(float, nullable=True),
        "MCC": pa.Column(int),
        "Errors?": pa.Column(str, nullable=True),
        "Is Fraud?": pa.Column(str, pa.Check.isin("Yes", "No")),
    },
    strict=True,
)


prep_data_schema = pa.DataFrameSchema(
    {
        "user": pa.Column(int, pa.Check.ge(0)),
        "card": pa.Column(int, pa.Check.ge(0)),
        "timestamp": pa.Column(int, pa.Check.ge(0)),
        "amount": pa.Column(float, pa.Check.between(-1000, 15000)),
        "use_chip": pa.Column(str),
        "merchant_name": pa.Column(int),
        "merchant_city": pa.Column(str),
        "merchant_state": pa.Column(str, nullable=True),
        "zip": pa.Column(int, nullable=True),
        "mcc": pa.Column(int),
        "errors": pa.Column(str, nullable=True),
        "is_fraud": pa.Column(int, pa.Check.isin(0, 1)),
    },
    strict=True,
)
