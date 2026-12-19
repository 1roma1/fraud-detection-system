import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.training.bundle import ModelBundle
from src.training.schemas import Dataset, EvaluationResult


class Evaluator:
    def evaluate(self, model: ModelBundle, dataset: Dataset) -> EvaluationResult:

        pred_probs = model.predict(dataset.features)

        return EvaluationResult(
            log_loss=np.round(log_loss(dataset.labels, pred_probs), 3),
            roc_auc=np.round(roc_auc_score(dataset.labels, pred_probs), 3),
            ap=np.round(average_precision_score(dataset.labels, pred_probs), 3),
        )
