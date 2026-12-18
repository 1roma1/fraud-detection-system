from pathlib import Path

# import mlflow
# import numpy as np
# from lightgbm import LGBMClassifier
# from xgboost import XGBClassifier

# from src.training.models.base import BaseModel


# class XGBModel(BaseModel):
#     def __init__(self):
#         self.model = XGBClassifier(objective="binary:logistic", eval_metric="logloss")

#     def fit(self, features: np.ndarray, labels: np.ndarray):
#         self.model.fit(features, labels)

#     def predict_proba(self, features: np.ndarray) -> np.ndarray:
#         return self.model.predict_proba(features)[:, 1]

#     def log_model(self):
#         return mlflow.xgboost.log_model(
#             xgb_model=self.model,
#             artifact_path="model",
#         )

#     def save(self, path: Path):
#         pass

#     def load(self):
#         pass


# class LGBModel(BaseModel):
#     def __init__(self):
#         self.model = LGBMClassifier(objective="binary")

#     def fit(self, features: np.ndarray, labels: np.ndarray):
#         self.model.fit(features, labels)

#     def predict_proba(self, features: np.ndarray) -> np.ndarray:
#         return self.model.predict_proba(features)[:, 1]

#     def log_model(self):
#         return mlflow.lightgbm.log_model(
#             lgb_model=self.model,
#             artifact_path="model",
#         )

#     def save(self, path: Path):
#         pass

#     def load(self):
#         pass

#     def get_optimization_space(self):
#         return {
#                     "objective": "binary",
#                     "metric": "average_precision",
#                     "verbosity": -1,
#                     "random_state": 42,
#                     "n_estimators": 1500,
#                     # 1. Shallower trees & smaller leaves to prevent memorizing rare outliers
#                     "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
#                     "num_leaves": trial.suggest_int("num_leaves", 7, 63),
#                     "max_depth": trial.suggest_int("max_depth", 3, 7),
#                     # 2. Allow smaller leaf populations so rare positives can form splits
#                     "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
#                     # 3. Test weighting vs. no weighting (1.0 = un-weighted)
#                     "scale_pos_weight": trial.suggest_float(
#                         "scale_pos_weight", 1.0, 50, log=True
#                     ),
#                     # 4. Feature & row subsampling to reduce variance
#                     "subsample": trial.suggest_float("subsample", 0.6, 1.0),
#                     "subsample_freq": 1,
#                     "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
#                     # 5. Stronger regularization
#                     "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
#                     "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
#                     # 6. Optional: limit how aggressively leaf weights update on rare gradients
#                     "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 5.0),
#                 }


import lightgbm as lgb
import numpy as np

from src.training.schemas import Dataset
from src.training.validation import RollingFolds


class LightGBMModel:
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

    def get_n_iter(self) -> int:
        if self.booster is None:
            raise RuntimeError("model is not fitted")
        return self.booster.best_iteration

    def set_n_iter(self, n_iter: int) -> None:
        self.max_rounds = n_iter
