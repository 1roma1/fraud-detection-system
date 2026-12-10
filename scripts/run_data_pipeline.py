import os

import polars as pl

from src.training.config import DataConfig
from src.training.data import (
    PREP_DATA_SCHEMA,
    RAW_DATA_SCHEMA,
    preprocess_data,
    validate_data,
)

if __name__ == "__main__":
    config = DataConfig()

    raw_data = pl.read_parquet(config.raw_dataset_path)
    raw_validation_result = validate_data(raw_data, RAW_DATA_SCHEMA)

    if raw_validation_result == "Ok":
        prep_data = preprocess_data(raw_data)
        prep_validation_result = validate_data(prep_data, PREP_DATA_SCHEMA)

        if prep_validation_result == "Ok":
            os.makedirs(config.prep_dataset_path.parent, exist_ok=True)
            prep_data.write_parquet(config.prep_dataset_path)
        else:
            print(prep_validation_result)
    else:
        print(raw_validation_result)
