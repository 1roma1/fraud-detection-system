import mlflow


class MlflowTracker:
    def __init__(self, uri: str, experiment: str):
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)

    def start(self) -> None:
        mlflow.start_run()

    def log_params(self, params: dict) -> None:
        mlflow.log_params(params)

    def log_trial(self, number: int, params: dict, score: float) -> None:
        with mlflow.start_run(run_name=f"trial-{number}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_score", score)

    def log_metrics(self, metrics: dict) -> None:
        mlflow.log_metrics(metrics)

    def finish(self, failed: bool = False) -> None:
        mlflow.end_run("FAILED" if failed else "FINISHED")
