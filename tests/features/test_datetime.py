from datetime import datetime

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.training.features import add_datetime_features

SCHEMA = {"year": pl.Int64, "month": pl.Int64, "day": pl.Int64, "time": pl.String}


def frame(*rows):
    return pl.DataFrame(list(rows), schema=SCHEMA, orient="row")


def features(year=2026, month=12, day=14, time="12:00", **kwargs):
    return add_datetime_features(frame((year, month, day, time)), **kwargs).row(
        0, named=True
    )


def test_timestamp_month_and_hour():
    row = features(2019, 3, 5, "07:45")
    assert row["timestamp"] == datetime(2019, 3, 5, 7, 45)
    assert row["month"] == 3
    assert row["hour"] == 7


@pytest.mark.parametrize(
    "day, weekday, weekend",
    [(14, 1, 0), (18, 5, 0), (19, 6, 1), (20, 7, 1)],  # December 2026
)
def test_day_of_week_and_weekend(day, weekday, weekend):
    row = features(day=day)
    assert row["day_of_week"] == weekday
    assert row["is_weekend"] == weekend


@pytest.mark.parametrize(
    "time, night",
    [
        ("21:59", 0),
        ("22:00", 1),
        ("00:00", 1),
        ("05:59", 1),
        ("06:00", 0),
        ("12:00", 0),
    ],
)
def test_night_boundaries(time, night):
    assert features(time=time)["is_night"] == night


def test_custom_night_window():
    assert features(time="23:00", night_start=23, night_end=5)["is_night"] == 1
    assert features(time="05:30", night_start=23, night_end=5)["is_night"] == 0


def test_bad_night_window():
    with pytest.raises(ValueError):
        add_datetime_features(frame(), night_start=1, night_end=5)


@pytest.mark.parametrize("row", [(2026, 2, 30, "10:00"), (2026, 1, 1, "25:00")])
def test_invalid_input_raises(row):
    with pytest.raises(pl.exceptions.PolarsError):
        add_datetime_features(frame(row))


def test_null_time_stays_null():
    row = features(time=None)
    for name in ("timestamp", "month", "hour", "day_of_week", "is_weekend", "is_night"):
        assert row[name] is None


def test_lazy_matches_eager():
    df = frame((2026, 12, 14, "23:10"), (2026, 12, 19, "08:00"))
    assert_frame_equal(
        add_datetime_features(df.lazy()).collect(), add_datetime_features(df)
    )
