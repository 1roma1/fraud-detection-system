import argparse

from src.training.config import TrainingConfig
from src.utils import load_yaml
from src.training.factory import build_training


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
    config = TrainingConfig.model_validate(config_file)

    pipeline = build_training(config)
    pipeline.run()
