import os

from src.training.config import DataConfig
from src.training.data import create_timestamp, ingest_data, split_data

if __name__ == "__main__":
    config = DataConfig()

    kaggle_data = ingest_data(config.kaggle_dataset, config.kaggle_file_path)
    kaggle_data = create_timestamp(kaggle_data)

    raw_data, simul_data = split_data(
        kaggle_data, split_ratio=config.simul_ratio, time_col="timestamp"
    )
    raw_data, simul_data = raw_data.drop("timestamp"), simul_data.drop("timestamp")

    os.makedirs(config.raw_dataset_path.parent, exist_ok=True)
    os.makedirs(config.simul_dataset_path.parent, exist_ok=True)

    raw_data.write_parquet(config.raw_dataset_path)
    simul_data.write_parquet(config.simul_dataset_path)
