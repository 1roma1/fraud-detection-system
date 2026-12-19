import polars as pl

from src.training.config import TrainingConfig
from src.training.evaluator import Evaluator
from src.training.models.boosting import LightGBMModel
from src.training.tracking import MlflowTracker
from src.training.train import TrainingPipeline
from src.training.tuners import NoTuner, OptunaTuner
from src.training.calibrator import PlattCalibrator

MODELS = {"lightgbm": LightGBMModel}


def build_training(config: TrainingConfig) -> TrainingPipeline:
    source = pl.read_parquet(config.data.features_path)

    base = config.model.params

    model_cls = MODELS[config.model.type]
    tracker = MlflowTracker(**config.tracking.model_dump())

    if config.tuning.type == "optuna":
        tuning = OptunaTuner(
            tracker, base, config.tuning.space, config.tuning.trials, config.seed
        )
    else:
        tuning = NoTuner(base)

    return TrainingPipeline(
        source=source,
        model_factory=lambda params: model_cls(params, config.seed),
        tracker=tracker,
        tuner=tuning,
        calibrator=PlattCalibrator(),
        data_config=config.data,
        feature_config=config.features,
        evaluator=Evaluator(),
    )
