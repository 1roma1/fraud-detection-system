from datetime import timedelta
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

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

    def _rolling_folds(self, df: pl.DataFrame, folds: int, gap_period: int, valid_period: int):
        start = df["event_timestamp"].min()
        end = df["event_timestamp"].max()
        for k in range(folds):
            train_start = start + timedelta(days=k *(gap_period + valid_period))
            train_end = end - timedelta(days=(folds - k)*(gap_period + valid_period))
            val_start = train_end + timedelta(days=gap_period)
            val_end = val_start + timedelta(days=valid_period)


            train = df.filter((pl.col("event_timestamp") >= train_start ) & (pl.col("event_timestamp") < train_end))
            val = df.filter((pl.col("event_timestamp") >= val_start) & (pl.col("event_timestamp") < val_end))
            if train["is_fraud"].sum() == 0 or val["is_fraud"].sum() == 0:
                raise ValueError("A fold has no fraud cases: use longer windows or more data")
            yield train, val

    def _cross_validation_fit(
        self, data: pl.DataFrame
    ) -> tuple[list[Metrics], Metrics]:
        results = []
        scores = []
        data_config = self.config.data
        feat_config = self.config.features
        folds = self._rolling_folds(
            data, data_config.n_folds, data_config.gap, data_config.valid
        )

        for fold, (train, val) in enumerate(folds):
            train_features, val_features = train[feat_config.columns].to_numpy(), val[feat_config.columns].to_numpy()
            train_labels, val_labels = train[feat_config.target].to_numpy(), val[feat_config.target].to_numpy()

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
            print(fold, metrics)
            results.append(metrics)

        scores = np.round(np.array(scores).mean(axis=0), 3)
        mean_result = Metrics(
            val_log_loss=scores[0], val_roc_auc=scores[1], val_ap=scores[2]
        )

        return results, mean_result

    def train(self, data: pl.DataFrame) -> tuple[list[Metrics], Metrics, BaseModel]:
        # features, labels = self._get_X_y(data)

        results, mean_result = self._cross_validation_fit(data)
        self.model.fit(
            data[self.config.features.columns].to_numpy(), 
            data[self.config.features.target].to_numpy()
        )

        return results, mean_result, self.model
