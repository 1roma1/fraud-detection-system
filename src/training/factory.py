import polars as pl

from src.training.train import TrainingPipeline
from src.training.config import TrainingConfig
from src.training.models.boosting import LightGBMModel
from src.training.tracking import MlflowTracker
from src.training.tuners import NoTuner

MODELS = {"lightgbm": LightGBMModel}


def build_training(config: TrainingConfig) -> TrainingPipeline:
    source = pl.read_parquet(config.data.features_path)

    base = config.model.params

    model_cls = MODELS[config.model.type]
    tracker = MlflowTracker(**config.tracking.model_dump())

    return TrainingPipeline(
        source=source,
        model_factory=lambda params: model_cls(params, config.seed),
        tracker=tracker,
        tuner=NoTuner(base),
        data_config=config.data,
        feature_config=config.features,
    )
