import optuna
import numpy as np
import lightgbm as lgb

from sklearn.metrics import average_precision_score
from optuna_integration.lightgbm import LightGBMPruningCallback


class HPO:
    def __init__(self, config):
        self.config = config

    def _objective(self, trial, folds):
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "verbosity": -1,
            "random_state": 42,
            "n_estimators": 1500,
            # 1. Shallower trees & smaller leaves to prevent memorizing rare outliers
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            # 2. Allow smaller leaf populations so rare positives can form splits
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            # 3. Test weighting vs. no weighting (1.0 = un-weighted)
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, 50, log=True
            ),
            # 4. Feature & row subsampling to reduce variance
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            # 5. Stronger regularization
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            # 6. Optional: limit how aggressively leaf weights update on rare gradients
            "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 5.0),
        }

        scores, best_iterations = [], []

        for fold, (train, val) in enumerate(folds):
            x_train, y_train = (
                train[self.config.features.columns],
                train[self.config.features.target],
            )
            x_val, y_val = (
                val[self.config.features.columns],
                val[self.config.features.target],
            )

            callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
            if fold == 0:
                callbacks.append(LightGBMPruningCallback(trial, "average_precision"))

            model = lgb.LGBMClassifier(**params)
            model.fit(x_train, y_train, eval_X=x_val, eval_y=y_val, callbacks=callbacks)

            y_pred = model.predict_proba(x_val)[:, 1]
            score = average_precision_score(y_val, y_pred)
            scores.append(score)

            best_iterations.append(model.best_iteration_)

            print(score, model.best_iteration_)

            trial.set_user_attr("best_iteration", int(np.mean(best_iterations)))

        return np.mean(scores)

    def optimize(self, folds) -> dict:
        study = optuna.create_study(
            direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=10)
        )
        study.optimize(lambda trial: self._objective(trial, folds), n_trials=20)

        print("Best CV AUC:", study.best_value)
        print("Best Params:", study.best_params)
        print("Optimal Trees:", study.best_trial.user_attrs["best_iteration"])
