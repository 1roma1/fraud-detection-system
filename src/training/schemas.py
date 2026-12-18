from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Dataset:
    features: pl.DataFrame
    labels: pl.DataFrame


@dataclass(frozen=True)
class CVResults:
    logloss: float
    average_precision: float
    roc_auc: float
    n_iter: int


@dataclass
class EvaluationResult:
    log_loss: float
    roc_auc: float
    ap: float
