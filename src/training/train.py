import polars as pl

from src.training.schemas import Dataset
from src.training.interfaces import ModelFactory, Tracker, Tuner, Model
from src.training.data import split_periods
from src.training.config import DataConfig, FeaturesConfig
from src.training.validation import RollingFolds, cross_validate


class TrainingPipeline:

    def __init__(self, source: pl.DataFrame, model_factory: ModelFactory, tracker: Tracker, tuner: Tuner,  data_config: DataConfig, feature_config: FeaturesConfig):
        self.source = source
        self.model_factory = model_factory
        self.tracker = tracker
        self.tuner = tuner

        self.data_config = data_config
        self.feature_config = feature_config

    def run(self):
        self.tracker.start()
        try:
            report = self._run()
        except Exception:
            self.tracker.finish(failed=True)
            raise

        self.tracker.finish()

    def _run(self):
        train_df, calib_df, test_df = split_periods(
            self.source, self.data_config.gap, self.data_config.calib, self.data_config.test
        )
        train_ds = Dataset(features=train_df[self.feature_config.columns], labels=train_df[self.feature_config.target])
        calib_ds = Dataset(features=calib_df[self.feature_config.columns], labels=calib_df[self.feature_config.target])
        test_ds = Dataset(features=test_df[self.feature_config.columns], labels=test_df[self.feature_config.target])

        folds = RollingFolds(train_df, self.data_config, self.feature_config)

        params = self.tuner.tune(self.model_factory, [])
        model = self.model_factory(params)
        result = cross_validate(model, folds)

        # model.fit(split.train, split.valid)

        # raw = model.predict(split.valid.X)
        # self.calibrator.fit(raw, split.valid.y)
        # bundle = ModelBundle(
        #     model=model, calibrator=self.calibrator,
        #     threshold=self.evaluator.threshold(self.calibrator.transform(raw)),
        #     columns=self.features.columns, feature_groups=self.features.names,
        #     params=params, data_version=data_version)

        # report = self.evaluator.evaluate(bundle, split.test)
        # champion = self.registry.champion()
        # # the champion's columns must also exist in this feature frame
        # baseline = self.evaluator.evaluate(champion, split.test) if champion else None

        # self.tracker.log_params(params)
        # self.tracker.log_metrics(report)
        # saved = self.registry.save(bundle)
        # if self.gate.passes(report, baseline):
        #     self.registry.promote(saved)
        # return report        