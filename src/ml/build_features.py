
from pathlib import Path

import pandas as pd


INPUT_PATH = "data/processed/daily_demand.csv"

OUTPUT_PATH = "data/processed/ml_features.csv"


FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
    "month",
    "is_weekend"
]


# ==================================================
# 1. FEATURE ENGINEERING
# ==================================================

def add_features(df):

    df = df.copy()

    # Historical demand features.

    df["lag_1"] = df["demand"].shift(1)

    df["lag_7"] = df["demand"].shift(7)

    df["lag_14"] = df["demand"].shift(14)

    df["lag_28"] = df["demand"].shift(28)

    # Rolling demand features.
    # Shift prevents target leakage.

    df["rolling_mean_7"] = (
        df["demand"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    df["rolling_mean_28"] = (
        df["demand"]
        .shift(1)
        .rolling(28)
        .mean()
    )

    # Calendar features.

    df["day_of_week"] = df.index.day_of_week

    df["month"] = df.index.month

    df["is_weekend"] = (
        df.index.day_of_week >= 5
    ).astype(int)

    return df


# ==================================================
# 2. BUILD TRAINING DATASET
# ==================================================

def build_features():

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["order_date"]
    )

    # Select the supported product category.

    df = df[
        df["category"] == "health_beauty"
    ]

    # Exclude sparse early history and
    # the incomplete final month.

    df = df[
        (df["order_date"] >= "2017-01-01")
        & (df["order_date"] < "2018-08-01")
    ]

    # Aggregate daily demand.

    df = (
        df.groupby("order_date")["demand"]
        .sum()
        .to_frame()
    )

    # Create a continuous daily calendar.

    dates = pd.date_range(
        "2017-01-01",
        "2018-07-31",
        freq="D"
    )

    df = df.reindex(
        dates,
        fill_value=0
    )

    df.index.name = "order_date"

    # Generate features.

    df = add_features(df)

    # Remove rows without sufficient history.

    df = df.dropna(
        subset=FEATURES
    )

    # Create the output directory.

    Path(OUTPUT_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the training dataset.

    df.to_csv(OUTPUT_PATH)

    print("Feature engineering completed.")

    print("Dataset shape:", df.shape)

    print(df.tail().to_string())


# ==================================================
# 3. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    build_features()
