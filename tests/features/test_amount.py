import math

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.training.features import add_amount_features


def frame(*values):
    return pl.DataFrame({"amount": list(values)}, schema={"amount": pl.Float64})


@pytest.mark.parametrize(
    "raw, amount, is_refund, is_zero",
    [(25.0, 25.0, 0, 0), (-25.0, -25.0, 1, 0), (0.0, 0.0, 0, 1)],
)
def test_amount_features(raw, amount, is_refund, is_zero):
    row = add_amount_features(frame(raw)).row(0, named=True)
    assert row["amount"] == amount
    assert row["amount_abs"] == abs(amount)
    assert row["amount_log"] == pytest.approx(math.log1p(abs(amount)))
    assert row["is_refund"] == is_refund
    assert row["is_zero_amount"] == is_zero


def test_null_stays_null():
    row = add_amount_features(frame(None)).row(0, named=True)
    assert all(value is None for value in row.values())


def test_original_column_and_row_order_preserved():
    df = frame(3.0, 1.0, 2.0)
    out = add_amount_features(df)
    assert_frame_equal(out.select("amount"), df)
    assert out["amount"].to_list() == [3.0, 1.0, 2.0]


def test_output_dtypes():
    schema = add_amount_features(frame(1.0)).schema
    assert (
        schema["amount"] == schema["amount_abs"] == schema["amount_log"] == pl.Float64
    )
    assert schema["is_refund"] == schema["is_zero_amount"] == pl.Int8


def test_lazy_matches_eager():
    df = frame(1.00, 2.00, None)
    assert_frame_equal(
        add_amount_features(df.lazy()).collect(), add_amount_features(df)
    )


def test_empty_frame():
    assert add_amount_features(frame()).height == 0
