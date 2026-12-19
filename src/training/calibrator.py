import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    def __init__(self):
        self.lr = LogisticRegression()

    def fit(self, raw: np.ndarray, y: np.ndarray) -> None:
        self.lr.fit(raw[:, None], y)

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(raw[:, None])[:, 1]
