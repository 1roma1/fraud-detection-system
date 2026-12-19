from dataclasses import dataclass

import numpy as np

from src.training.interfaces import Calibrator, Model


@dataclass
class ModelBundle:
    """Everything that must be deployed together."""

    model: Model
    calibrator: Calibrator
    params: dict

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.calibrator.transform(self.model.predict(X))
