from pathlib import Path

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.training.models.base import BaseModel


class LogregModel(BaseModel):
    def __init__(self):
        self.model = LogisticRegression(class_weight="balanced")

    def fit(self, features: np.ndarray, labels: np.ndarray):
        self.model.fit(features, labels)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(features)[:, 1]

    def log_model(self):
        return mlflow.sklearn.log_model(
            sk_model=self.model,
            artifact_path="model",
        )

    def save(self, path: Path):
        pass

    def load(self):
        pass
