import lightgbm as lgb
import numpy as np

from src.training.schemas import Dataset


class LightGBMModel:

    model_type: str = "lightgbm"
    model_ext: str = "txt"

    def __init__(self, params: dict, seed: int):
        params = dict(params)
        self.max_rounds = params.pop("max_rounds")
        self.early_stopping = params.pop("early_stopping")
        self.params = {
            "objective": "binary",
            "metric": "average_precision",
            "seed": seed,
            "verbosity": -1,
            **params,
        }
        self.booster: lgb.Booster | None = None

    def fit(self, train: Dataset, valid: Dataset = None) -> None:
        dtrain = lgb.Dataset(train.features, train.labels)

        if valid is not None:
            valid_sets = [lgb.Dataset(valid.features, valid.labels, reference=dtrain)]
            callbacks = [lgb.early_stopping(self.early_stopping, verbose=False)]
        else:
            valid_sets, callbacks = None, None

        self.booster = lgb.train(
            self.params,
            dtrain,
            self.max_rounds,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("model is not fitted")
        return self.booster.predict(X)

    def save_model(self, path: str):
        self.booster.save_model(path)

    def get_n_iter(self) -> int:
        if self.booster is None:
            raise RuntimeError("model is not fitted")
        return self.booster.best_iteration

    def set_n_iter(self, n_iter: int) -> None:
        self.max_rounds = n_iter
