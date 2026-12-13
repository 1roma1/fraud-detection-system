from pathlib import Path

import mlflow
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.training.models.base import BaseModel


class XGBModel(BaseModel):
    def __init__(self):
        self.model = XGBClassifier(objective="binary:logistic", eval_metric="logloss")

    def fit(self, features: np.ndarray, labels: np.ndarray):
        self.model.fit(features, labels)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(features)[:, 1]

    def log_model(self):
        return mlflow.xgboost.log_model(
            xgb_model=self.model,
            artifact_path="model",
        )

    def save(self, path: Path):
        pass

    def load(self):
        pass


class LGBModel(BaseModel):
    def __init__(self):
        self.model = LGBMClassifier(objective='binary')
                                    
    def fit(self, features: np.ndarray, labels: np.ndarray):
        self.model.fit(features, labels)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(features)[:, 1]

    def log_model(self):
        return mlflow.lightgbm.log_model(
            lgb_model=self.model,
            artifact_path="model",
        )

    def save(self, path: Path):
        pass

    def load(self):
        pass
