from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String, UnixTimestamp
from feast.value_type import ValueType

REPO_ROOT = Path(__file__).resolve().parents[1]


card = Entity(
    name="card",
    join_keys=["card_id"],
    value_type=ValueType.STRING,
    description="A single credit card",
)

features_source = FileSource(
    name="transaction_feature_source",
    path=str(REPO_ROOT / "data" / "features" / "features.parquet"),
    timestamp_field="event_timestamp",
)


DEFAULT_TTL = timedelta(days=10000)

transaction_features = FeatureView(
    name="card_features",
    entities=[card],
    ttl=DEFAULT_TTL,
    schema=[
        Field(name="event_timestamp", dtype=UnixTimestamp),
        Field(name="card_id", dtype=String),
        Field(name="user", dtype=Int64),
        Field(name="card", dtype=Int64),
        Field(name="amount", dtype=Float64),
        Field(name="prev_calendar_day_sum", dtype=Float64),
    ],
    online=True,
    source=features_source,
    description="Raw card-level features.",
)


# transaction_label = FeatureView(
#     name="transaction_label",
#     entities=[transaction],
#     ttl=DEFAULT_TTL,
#     schema=[
#         Field(name="isFraud", dtype=Int64),
#     ],
#     online=False,
#     source=uid_features_source,
#     description="Fraud label (isFraud) for the transaction entity. Not served online.",
# )

transaction_features_service = FeatureService(
    name="transaction_features",
    features=[transaction_features],
)
