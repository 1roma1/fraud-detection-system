import polars as pl

from src.training.data import preprocess_data


def test_preprocess_data():
    raw_df = pl.DataFrame(
        {
            "User": [0, 0, 0, 0, 0],
            "Card": [0, 0, 0, 0, 0],
            "Year": [2002, 2002, 2002, 2002, 2002],
            "Month": [9, 9, 9, 9, 9],
            "Day": [1, 1, 2, 2, 3],
            "Time": ["06:21", "06:42", "06:22", "17:45", "06:23"],
            "Amount": ["$134.09", "$38.48", "$120.34", "$128.95", "$104.71"],
            "Use Chip": [
                "Swipe Transaction",
                "Swipe Transaction",
                "Swipe Transaction",
                "Swipe Transaction",
                "Swipe Transaction",
            ],
            "Merchant Name": [
                3527213246127876953,
                -727612092139916043,
                -727612092139916043,
                3414527459579106770,
                5817218446178736267,
            ],
            "Merchant City": [
                "La Verne",
                "Monterey Park",
                "Monterey Park",
                "Monterey Park",
                "La Verne",
            ],
            "Merchant State": ["CA", "CA", "CA", "CA", "CA"],
            "Zip": [91750, 91754, 91754, 91754, 91750],
            "MCC": [5300, 5411, 5411, 5651, 5912],
            "Errors?": [None, None, None, None, None],
            "Is Fraud?": ["No", "No", "No", "No", "No"],
        }
    )

    required_cols = [
        "user",
        "card",
        "year",
        "month",
        "day",
        "time",
        "amount",
        "use_chip",
        "merchant_name",
        "merchant_city",
        "merchant_state",
        "zip",
        "mcc",
        "errors",
        "is_fraud",
    ]
    required_dtypes = [
        pl.Int64,
        pl.Int64,
        pl.Int64,
        pl.Int64,
        pl.Int64,
        pl.String,
        pl.Float64,
        pl.String,
        pl.Int64,
        pl.String,
        pl.String,
        pl.Int64,
        pl.Int64,
        pl.String,
        pl.Int64,
    ]

    prep_df = preprocess_data(raw_df)

    assert prep_df.columns == required_cols
    assert prep_df.dtypes == required_dtypes
