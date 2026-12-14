import random
from datetime import datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.training.features import WINDOWS, add_velocity_features

T0 = datetime(2026, 1, 1, 12, 0)


def frame(*rows):
    """Rows are (user, card, minutes after T0, amount)."""
    return pl.DataFrame(
        [(u, c, T0 + timedelta(minutes=m), a) for u, c, m, a in rows],
        schema={
            "user": pl.Int64,
            "card": pl.Int64,
            "timestamp": pl.Datetime("us"),
            "amount": pl.Float64,
        },
        orient="row",
    )


def test_first_transaction_has_empty_history():
    row = add_velocity_features(frame((1, 0, 0, 5.0))).row(0, named=True)
    for entity in ("card", "user"):
        assert row[f"{entity}_count_1h"] == 0
        assert row[f"{entity}_sum_1h"] == 0
        assert row[f"{entity}_mean_1h"] is None


def test_card_and_user_are_separate():
    out = add_velocity_features(
        frame((1, 0, 0, 10.0), (1, 1, 1, 20.0), (2, 0, 2, 30.0), (1, 0, 3, 40.0))
    )
    assert out["card_sum_1h"].to_list() == [0, 0, 0, 10]
    assert out["user_sum_1h"].to_list() == [0, 10, 0, 30]


def test_input_order_is_preserved():
    df = frame((1, 0, 5, 2.0), (1, 0, 0, 1.0))
    out = add_velocity_features(df)
    assert_frame_equal(out.select(df.columns), df)
    assert out["card_count_1h"].to_list() == [1, 0]


def test_future_rows_do_not_change_the_past():
    past = [(1, 0, 0, 1.0), (1, 0, 5, 2.0)]
    full = add_velocity_features(frame(*past, (1, 0, 5, 99.0), (1, 0, 6, 99.0)))
    assert_frame_equal(full.head(2), add_velocity_features(frame(*past)))


def test_matches_brute_force():
    rng = random.Random(0)
    rows = [
        (
            rng.randrange(3),
            rng.randrange(2),
            rng.choice([0, 1, 9, 10, 11, 60, 1440, rng.randrange(200_000)]),
            float(rng.randrange(-50, 500)),
        )
        for _ in range(300)
    ]
    out = add_velocity_features(frame(*rows)).to_dicts()

    for i, (user, card, minute, _) in enumerate(rows):
        earlier = [
            r for j, r in enumerate(rows) if (r[2], j) < (minute, i) and r[0] == user
        ]
        for entity, history in (
            ("user", earlier),
            ("card", [r for r in earlier if r[1] == card]),
        ):
            for name, size in WINDOWS.items():
                amounts = [r[3] for r in history if minute - r[2] <= size]
                assert out[i][f"{entity}_count_{name}"] == len(amounts)
                assert out[i][f"{entity}_sum_{name}"] == pytest.approx(sum(amounts))
                mean = sum(amounts) / len(amounts) if amounts else None
                assert out[i][f"{entity}_mean_{name}"] == pytest.approx(mean)


def test_lazy_matches_eager():
    df = frame((1, 0, 0, 1.0), (1, 0, 3, 2.0))
    assert_frame_equal(
        add_velocity_features(df.lazy()).collect(), add_velocity_features(df)
    )
