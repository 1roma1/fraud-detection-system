import os

import polars as pl

from src.training.config import DataConfig
from src.training.features import create_features

if __name__ == "__main__":
    config = DataConfig()

    prep_data = pl.read_parquet(config.prep_dataset_path)
    features = create_features(prep_data)

    os.makedirs(config.features_path.parent, exist_ok=True)
    features.write_parquet(config.features_path)
