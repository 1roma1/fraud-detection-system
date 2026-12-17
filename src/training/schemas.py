from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Dataset:
    features: pl.DataFrame
    labels: pl.DataFrame
