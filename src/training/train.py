from dataclasses import asdict

import polars as pl

from src.training.bundle import ModelBundle
from src.training.config import DataConfig, FeaturesConfig
from src.training.data import split_periods
from src.training.interfaces import (
    Calibrator,
    Evaluator,
    ModelFactory,
    Tracker,
    Tuner,
)
from src.training.schemas import Dataset
from src.training.validation import RollingFolds, cross_validate


class TrainingPipeline:
    def __init__(
        self,
        source: pl.DataFrame,
        model_factory: ModelFactory,
        tracker: Tracker,
        tuner: Tuner,
        calibrator: Calibrator,
        evaluator: Evaluator,
        data_config: DataConfig,
        feature_config: FeaturesConfig,
    ):
        self.source = source
        self.model_factory = model_factory
        self.tracker = tracker
        self.tuner = tuner
        self.calibrator = calibrator
        self.evaluator = evaluator

        self.data_config = data_config
        self.feature_config = feature_config

    def run(self):
        self.tracker.start()
        try:
            self._run()
        except Exception:
            self.tracker.finish(failed=True)
            raise

        self.tracker.finish()

    def _run(self):
        train_df, calib_df, test_df = split_periods(
            self.source,
            self.data_config.gap,
            self.data_config.calib,
            self.data_config.test,
        )
        train_ds = Dataset(
            features=train_df[self.feature_config.columns],
            labels=train_df[self.feature_config.target],
        )
        calib_ds = Dataset(
            features=calib_df[self.feature_config.columns],
            labels=calib_df[self.feature_config.target],
        )
        test_ds = Dataset(
            features=test_df[self.feature_config.columns],
            labels=test_df[self.feature_config.target],
        )

        folds = RollingFolds(train_df, self.data_config, self.feature_config)

        params = self.tuner.tune(self.model_factory, folds)
        model = self.model_factory(params)
        cv_result = cross_validate(model, folds)

        model.set_n_iter(cv_result.n_iter)
        model.fit(train_ds)

        raw = model.predict(calib_ds.features)
        self.calibrator.fit(raw, calib_ds.labels)

        bundle = ModelBundle(model=model, calibrator=self.calibrator, params=params)

        eval_result = self.evaluator.evaluate(bundle, test_ds)

        self.tracker.log_params(params)
        self.tracker.log_metrics({f"val_{k}": v for k, v in asdict(cv_result).items()})
        self.tracker.log_metrics(
            {f"test_{k}": v for k, v in asdict(eval_result).items()}
        )
        self.tracker.log_model(bundle)
