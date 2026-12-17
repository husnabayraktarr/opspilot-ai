
import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.build_features import (
    FEATURES,
    add_features
)


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed"
    / "daily_demand.csv"
)

OUTPUT_PATH = (
    ROOT / "data" / "processed"
    / "retraining_features.csv"
)

REPORT_PATH = (
    ROOT / "reports" / "retraining"
    / "dataset_report.json"
)

CATEGORY = "health_beauty"

START_DATE = "2017-01-01"

# Conservative cutoff for historical replay.
END_DATE = "2018-08-11"


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def prepare_dataset():

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["order_date"]
    )

    required = [
        "order_date",
        "category",
        "demand"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df[
        df["category"] == CATEGORY
    ].copy()

    df = df[
        df["order_date"].between(
            START_DATE,
            END_DATE
        )
    ]

    if df.empty:
        raise ValueError(
            "No demand observations found."
        )

    if not np.isfinite(df["demand"]).all():
        raise ValueError(
            "Invalid demand values."
        )

    if (df["demand"] < 0).any():
        raise ValueError(
            "Negative demand detected."
        )

    daily = (
        df.groupby("order_date")["demand"]
        .sum()
        .sort_index()
        .to_frame()
    )

    if daily.index.max() < pd.Timestamp(END_DATE):
        raise ValueError(
            "Insufficient source date coverage."
        )

    dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )

    missing_dates = dates.difference(
        daily.index
    )

    daily = daily.reindex(
        dates,
        fill_value=0
    )

    daily.index.name = "order_date"

    featured = add_features(daily)

    featured = featured.dropna(
        subset=FEATURES
    )

    if not np.isfinite(
        featured[FEATURES].to_numpy()
    ).all():

        raise ValueError(
            "Invalid engineered features."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    featured.to_csv(OUTPUT_PATH)

    report = {
        "category": CATEGORY,
        "history_start": START_DATE,
        "history_end": END_DATE,
        "feature_start": str(
            featured.index.min().date()
        ),
        "feature_end": str(
            featured.index.max().date()
        ),
        "calendar_rows": len(daily),
        "feature_rows": len(featured),
        "zero_filled_dates": len(missing_dates),
        "feature_columns": FEATURES,
        "source_sha256": file_hash(INPUT_PATH),
        "dataset_sha256": file_hash(OUTPUT_PATH),
        "missing_date_policy": (
            "Assume zero demand for absent dates"
        )
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2
        )

    print("\nRETRAINING DATASET")
    print("=" * 65)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nLATEST FEATURE ROWS")
    print(featured.tail().round(2).to_string())

    print("\nDataset preparation completed.")

    return featured


if __name__ == "__main__":
    prepare_dataset()
