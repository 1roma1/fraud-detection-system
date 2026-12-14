import os

import polars as pl

from src.training.config import DataConfig
from src.training.data import ingest_data

if __name__ == "__main__":
    config = DataConfig()

    kaggle_data = ingest_data(config.kaggle_dataset, config.kaggle_file_path)

    raw_data, simul_data = (
        kaggle_data.filter((pl.col("Year") >= 2015) & (pl.col("Year") < 2020)),
        kaggle_data.filter(pl.col("Year") == 2020),
    )

    os.makedirs(config.raw_dataset_path.parent, exist_ok=True)
    os.makedirs(config.simul_dataset_path.parent, exist_ok=True)

    raw_data.write_parquet(config.raw_dataset_path)
    simul_data.write_parquet(config.simul_dataset_path)
