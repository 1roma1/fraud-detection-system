from dataclasses import dataclass

import matplotlib.pyplot as plt
import polars as pl
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.frozen import FrozenEstimator

from src.training.config import ExperimentConfig
from src.training.models.base import BaseModel


@dataclass
class CalibrationResult:
    test_log_loss: float
    test_roc_auc: float
    test_ap: float


class Calibrator:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def calibrate(self, model: BaseModel, data: pl.DataFrame) -> CalibrationResult:
        features = data[self.config.features.columns].to_numpy()
        labels = data[self.config.features.target].to_numpy()
        pred_probs = model.predict_proba(features)

        calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(model.model),
            method="isotonic",
        )
        calibrated_model.fit(features, labels)

        calib_prep_probs = calibrated_model.predict_proba(features)

        fig, ax = plt.subplots(figsize=(6, 6))
        CalibrationDisplay.from_predictions(
            labels,
            pred_probs,
            n_bins=10,
            strategy="quantile",
            name="Raw XGBoost",
            ax=ax,
        )
        CalibrationDisplay.from_predictions(
            labels,
            calib_prep_probs[:, 1],
            n_bins=10,
            strategy="quantile",
            name="Calibrated XGBoost",
            ax=ax,
        )
        plt.show()
