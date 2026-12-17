import polars as pl
from datetime import timedelta

from sklearn.metrics import average_precision_score, roc_auc_score

from src.training.schemas import Dataset
from src.training.interfaces import Model
from src.training.config import DataConfig, FeaturesConfig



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


def cross_validate(model: Model, folds: RollingFolds):
    aps = []
    roc_aucs = []

    for i, (train_ds, val_ds) in enumerate(folds):
        model.fit(train_ds, val_ds)
        scores = model.predict(val_ds.features)

        ap = average_precision_score(val_ds.labels, scores)
        roc_auc = roc_auc_score(val_ds.labels, scores)

        print(f"{i}: {ap:.2f}, {roc_auc:.2f}")

        aps.append(ap)
        roc_aucs.append(roc_auc)



