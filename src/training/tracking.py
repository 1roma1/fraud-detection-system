import json
import tempfile
from pathlib import Path

import lightgbm as lgb

import numpy as np
import pandas as pd
import mlflow

from src.training.bundle import ModelBundle


class FraudModel(mlflow.pyfunc.PythonModel):

    def _load_model(type: str, path: str):
        if type == "lightgbm":
            return lgb.Booster(model_file=path)

    def load_context(self, context):
        cfg = json.loads(Path(context.artifacts["config"]).read_text())
        self.model = self._load_model(cfg["model_type"], context.artifacts["booster"])
        # self.columns = cfg["columns"]
        self.coef = cfg["calibrator"]["coef"]
        self.intercept = cfg["calibrator"]["intercept"]
        # self.thresholds = cfg["thresholds"]          

    def predict(self, context, model_input: pd.DataFrame, params=None):
        raw = self.model.predict(model_input.to_numpy())
        p = 1 / (1 + np.exp(-(self.coef * raw + self.intercept)))
        out = pd.DataFrame({"score": p})
        # for name, t in self.thresholds.items():
        #     out[name] = p >= t
        return out



class MlflowTracker:
    def __init__(self, uri: str, experiment: str):
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)

    def start(self) -> None:
        mlflow.start_run()

    def log_params(self, params: dict) -> None:
        mlflow.log_params(params)

    def log_trial(self, number: int, params: dict, scores: dict) -> None:
        with mlflow.start_run(run_name=f"trial-{number}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metrics(scores)

    def log_metrics(self, metrics: dict) -> None:
        mlflow.log_metrics(metrics)

    def finish(self, failed: bool = False) -> None:
        mlflow.end_run("FAILED" if failed else "FINISHED")

    def log_model(self, bundle: ModelBundle):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bundle.model.save_model(str(tmp / f"model.{bundle.model.model_ext}"))
            (tmp / "config.json").write_text(json.dumps({
                # "thresholds": thresholds,
                "model_type": bundle.model.model_type,
                "calibrator": {"coef": float(bundle.calibrator.lr.coef_[0, 0]),
                            "intercept": float(bundle.calibrator.lr.intercept_[0])},
            }))

            info = mlflow.pyfunc.log_model(
                name="fraud_model",
                python_model=FraudModel(),
                artifacts={"booster": str(tmp / f"model.{bundle.model.model_ext}"), "config": str(tmp / "config.json")},
            )
        return info