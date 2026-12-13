import argparse

import polars as pl

from src.training.config import ExperimentConfig
from src.training.data import split_periods
from src.training.experiment import Experiment
from src.utils import load_yaml


def get_args():
    parser = argparse.ArgumentParser(prog="Experiment")
    parser.add_argument(
        "-e",
        "--experiment",
        type=str,
        required=True,
        help="Experiment configuration file",
    )
    return vars(parser.parse_args())


if __name__ == "__main__":
    args = get_args()

    config_file = load_yaml(args["experiment"])
    config = ExperimentConfig.model_validate(config_file)

    feat_df = pl.read_parquet(config.data.features_path)
    train_df, calib_df, test_df = split_periods(
        feat_df, config.data.gap, config.data.calib, config.data.test
    )

    experiment = Experiment(config)
    experiment.run_experiment(train_df, calib_df, test_df)
