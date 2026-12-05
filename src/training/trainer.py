from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.training.config import ExperimentConfig
from src.training.models.base import BaseModel
from src.training.models.register import REGISTER


@dataclass
class Metrics:
    val_log_loss: float
    val_roc_auc: float
    val_ap: float


class Trainer:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.model = REGISTER[config.model.name]()

    def _get_X_y(self, data: pl.DataFrame):
        features = (
            data[[self.config.features.timestamp] + self.config.features.columns]
            .sort(by=self.config.features.timestamp)
            .drop(self.config.features.timestamp)
            .to_numpy()
        )
        labels = data[self.config.features.target].to_numpy()
        return features, labels

    def _get_cv_folds(self, features: np.ndarray):
        tscv = TimeSeriesSplit(n_splits=5)
        return [(train_idx, val_idx) for train_idx, val_idx in tscv.split(features)]

    def _cross_validation_fit(
        self, features: np.ndarray, labels: np.ndarray
    ) -> tuple[list[Metrics], Metrics]:
        results = []
        scores = []
        folds = self._get_cv_folds(features)

        for fold, (train_idx, val_idx) in enumerate(folds):
            train_features, val_features = features[train_idx], features[val_idx]
            train_labels, val_labels = labels[train_idx], labels[val_idx]

            self.model.fit(train_features, train_labels)
            pred_probs = self.model.predict_proba(val_features)

            ll = log_loss(val_labels, pred_probs)
            roc_auc = roc_auc_score(val_labels, pred_probs)
            ap = average_precision_score(val_labels, pred_probs)

            scores.append([ll, roc_auc, ap])

            metrics = Metrics(
                val_log_loss=np.round(ll, 3),
                val_roc_auc=np.round(roc_auc, 3),
                val_ap=np.round(ap, 3),
            )
            results.append(metrics)

        scores = np.round(np.array(scores).mean(axis=0), 3)
        mean_result = Metrics(
            val_log_loss=scores[0], val_roc_auc=scores[1], val_ap=scores[2]
        )

        return results, mean_result

    def train(self, data: pl.DataFrame) -> tuple[list[Metrics], Metrics, BaseModel]:
        features, labels = self._get_X_y(data)

        results, mean_result = self._cross_validation_fit(features, labels)
        self.model.fit(features, labels)

        return results, mean_result, self.model
