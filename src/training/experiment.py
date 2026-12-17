from dataclasses import asdict

import mlflow
import polars as pl

from src.training.calibrator import Calibrator
from src.training.config import ExperimentConfig
from src.training.evaluator import Evaluator
from src.training.trainer import Trainer
from src.training.hpo import HPO
from src.training.validation import RollingFolds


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
        self.calibrator = Calibrator(config)
        self.hpo = HPO(config)

    def run_experiment(
        self, train_df: pl.DataFrame, calib_df: pl.DataFrame, test_df: pl.DataFrame
    ):
        mlflow.set_tracking_uri(self.config.tracking.uri)

        experiment = mlflow.set_experiment(
            experiment_id=get_or_create_experiment(self.config.name)
        )
        with mlflow.start_run(experiment_id=experiment.experiment_id):
            folds = RollingFolds(
                train_df,
                self.config.data.n_folds,
                self.config.data.gap,
                self.config.data.valid,
            )

            if self.config.hp_optimize:
                result = self.hpo.optimize(folds)
            # _, val_results, model = self.trainer.train(train_df)
            # eval_results = self.evaluator.evaluate(model, test_df)
            # self.calibrator.calibrate(model, calib_df)

            # mlflow.log_metrics(asdict(val_results))
            # mlflow.log_metrics(asdict(eval_results))

            # model.log_model()
