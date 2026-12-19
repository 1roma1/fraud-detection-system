from datetime import timedelta

import polars as pl
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.training.config import DataConfig, FeaturesConfig
from src.training.interfaces import Model
from src.training.schemas import CVResults, Dataset


class RollingFolds:
    def __init__(
        self, df: pl.DataFrame, data_config: DataConfig, features_config: FeaturesConfig
    ):
        self.df = df
        self.data_config = data_config
        self.features_config = features_config

    def __iter__(self):
        start = self.df["timestamp"].min()
        end = self.df["timestamp"].max()
        for k in range(self.data_config.n_folds):
            train_start = start + timedelta(
                days=k * (self.data_config.gap + self.data_config.valid)
            )
            train_end = end - timedelta(
                days=(self.data_config.n_folds - k)
                * (self.data_config.gap + self.data_config.valid)
            )
            val_start = train_end + timedelta(days=self.data_config.gap)
            val_end = val_start + timedelta(days=self.data_config.valid)
            train = self.df.filter(
                (pl.col("timestamp") >= train_start) & (pl.col("timestamp") < train_end)
            )
            val = self.df.filter(
                (pl.col("timestamp") >= val_start) & (pl.col("timestamp") < val_end)
            )
            if train["is_fraud"].sum() == 0 or val["is_fraud"].sum() == 0:
                raise ValueError(
                    "A fold has no fraud cases: use longer windows or more data"
                )
            yield (
                Dataset(
                    features=train[self.features_config.columns],
                    labels=train[self.features_config.target],
                ),
                Dataset(
                    features=val[self.features_config.columns],
                    labels=val[self.features_config.target],
                ),
            )


def cross_validate(model: Model, folds: RollingFolds) -> CVResults:
    lls, aps, roc_aucs, n_iters = [], [], [], []

    for i, (train_ds, val_ds) in enumerate(folds):
        model.fit(train_ds, val_ds)
        scores = model.predict(val_ds.features)

        ll = log_loss(val_ds.labels, scores)
        ap = average_precision_score(val_ds.labels, scores)
        roc_auc = roc_auc_score(val_ds.labels, scores)
        n_iter = model.get_n_iter()

        print(
            f"{i}| n_iter: {n_iter}, logloss: {ll:.2f}, average_prcision: {ap:.2f}, roc_auc: {roc_auc:.2f}"
        )

        lls.append(ll)
        aps.append(ap)
        roc_aucs.append(roc_auc)
        n_iters.append(n_iter)

    return CVResults(
        logloss=round(sum(lls) / len(lls), 3),
        average_precision=round(sum(aps) / len(aps), 3),
        roc_auc=round(sum(roc_aucs) / len(roc_aucs), 3),
        n_iter=int(sum(n_iters) / len(n_iters)),
    )
