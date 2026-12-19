from dataclasses import asdict

import optuna

from src.training.interfaces import ModelFactory, Tracker
from src.training.validation import RollingFolds, cross_validate


class NoTuner:
    def __init__(self, params: dict):
        self.params = params

    def tune(self, factory: ModelFactory, folds: list) -> dict:
        return dict(self.params)


class OptunaTuner:
    def __init__(
        self, tracker: Tracker, base: dict, space: dict, trials: int, seed: int
    ):
        self.base, self.space, self.trials = base, space, trials
        self.seed = seed
        self.tracker = tracker

    def _suggest(self, trial: optuna.Trial) -> dict:
        methods = {"int": trial.suggest_int, "float": trial.suggest_float}
        return {
            name: methods[s["type"]](name, s["low"], s["high"], log=s.get("log", False))
            for name, s in self.space.items()
        }

    def tune(self, factory: ModelFactory, folds: RollingFolds) -> dict:
        def objective(trial: optuna.Trial) -> float:
            params = {**self.base, **self._suggest(trial)}
            cv_results = cross_validate(factory(params), folds)
            self.tracker.log_trial(
                trial.number,
                params,
                {f"val_{k}": v for k, v in asdict(cv_results).items()},
            )
            return cv_results.average_precision

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed)
        )
        study.optimize(objective, n_trials=self.trials)
        return {**self.base, **study.best_params}
