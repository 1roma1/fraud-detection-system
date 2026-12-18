from pathlib import Path

from pydantic import BaseModel


class DataConfig(BaseModel):
    kaggle_dataset: str = "ealtman2019/credit-card-transactions"
    kaggle_file_path: str = "credit_card_transactions-ibm_v2.csv"

    raw_dataset_path: Path = Path("data/raw/raw_transactions.parquet")
    prep_dataset_path: Path = Path("data/prep/prep_transactions.parquet")
    simul_dataset_path: Path = Path("data/simul/simul_transactions.parquet")
    features_path: Path = Path("data/features/features.parquet")

    gap: int = 30
    valid: int = 120
    calib: int = 90
    test: int = 90
    n_folds: int = 2


class ModelConfig(BaseModel):
    type: str
    params: dict
    path: str = None


class FeaturesConfig(BaseModel):
    timestamp: str = "event_timestamp"
    target: str = "is_fraud"

    columns: list


class TrackingConfig(BaseModel):
    uri: str
    experiment: str


class TuningConfig(BaseModel):
    type: str
    trials: int
    space: dict


class TrainingConfig(BaseModel):
    name: str
    seed: int

    data: DataConfig = DataConfig()
    features: FeaturesConfig
    model: ModelConfig
    tracking: TrackingConfig
    tuning: TuningConfig
