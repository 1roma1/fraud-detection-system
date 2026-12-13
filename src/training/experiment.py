from dataclasses import asdict

import mlflow
import polars as pl

from src.training.config import ExperimentConfig
from src.training.evaluator import Evaluator
from src.training.trainer import Trainer


def get_or_create_experiment(experiment_name: str) -> str:
    """Create a mlflow experiment and return its id"""

    if experiment := mlflow.get_experiment_by_name(experiment_name):
        return experiment.experiment_id
    else:
        return mlflow.create_experiment(experiment_name)


class Experiment:
    def __init__(self, config: ExperimentConfig):
        self.config = config

        self.trainer = Trainer(config)
        self.evaluator = Evaluator(config)

    def run_experiment(self, train_df: pl.DataFrame, calib_df: pl.DataFrame, test_df: pl.DataFrame):
        mlflow.set_tracking_uri(self.config.tracking.uri)

        experiment = mlflow.set_experiment(
            experiment_id=get_or_create_experiment(self.config.name)
        )
        with mlflow.start_run(experiment_id=experiment.experiment_id):
            _, val_results, model = self.trainer.train(train_df)
            eval_results = self.evaluator.evaluate(model, test_df)

            mlflow.log_metrics(asdict(val_results))
            mlflow.log_metrics(asdict(eval_results))

            model.log_model()
