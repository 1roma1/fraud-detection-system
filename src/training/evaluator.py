from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.training.interfaces import Model
from src.training.schemas import Dataset, EvaluationResult


class Evaluator:
    def evaluate(self, model: Model, dataset: Dataset) -> EvaluationResult:

        pred_probs = model.predict(dataset.features)

        return EvaluationResult(
            log_loss=np.round(log_loss(dataset.labels, pred_probs), 3),
            roc_auc=np.round(roc_auc_score(dataset.labels, pred_probs), 3),
            ap=np.round(average_precision_score(dataset.labels, pred_probs), 3),
        )
