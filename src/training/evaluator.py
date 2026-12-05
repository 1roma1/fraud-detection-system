from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.training.config import ExperimentConfig
from src.training.models.base import BaseModel


@dataclass
class EvaluationResult:
    test_log_loss: float
    test_roc_auc: float
    test_ap: float


class Evaluator:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def evaluate(self, model: BaseModel, data: pl.DataFrame) -> EvaluationResult:
        features = data[self.config.features.columns].to_numpy()
        labels = data[self.config.features.target].to_numpy()
        pred_probs = model.predict_proba(features)

        return EvaluationResult(
            test_log_loss=np.round(log_loss(labels, pred_probs), 3),
            test_roc_auc=np.round(roc_auc_score(labels, pred_probs), 3),
            test_ap=np.round(average_precision_score(labels, pred_probs), 3),
        )
