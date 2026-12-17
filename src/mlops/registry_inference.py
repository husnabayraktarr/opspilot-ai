
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from src.ml.build_features import (
    FEATURES,
    add_features
)


ROOT_DIR = Path(__file__).resolve().parents[2]



CATEGORY = "health_beauty"

HISTORY_PATH = (
    ROOT_DIR / "data" / "processed"
    / "daily_demand.csv"
)

HISTORY_START = "2017-01-01"
HISTORY_END = "2018-07-31"


def load_champion():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    if version.status != "READY":
        raise RuntimeError("Champion is not READY.")

    # Pin the version for reproducible inference.
    model_uri = (
        f"models:/{MODEL_NAME}/{version.version}"
    )

    model = mlflow.pyfunc.load_model(model_uri)

    metadata = {
        "model_name": MODEL_NAME,
        "model_version": str(version.version),
        "model_uri": model_uri,
        "run_id": version.run_id
    }

    print("\nCHAMPION MODEL LOADED")
    print("-" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Version: {version.version}")
    print(f"URI: {model_uri}")

    return model, metadata


def load_history():

    df = pd.read_csv(
        HISTORY_PATH,
        parse_dates=["order_date"]
    )

    df = df[
        (df["category"] == CATEGORY)
        & (df["order_date"] >= HISTORY_START)
        & (df["order_date"] <= HISTORY_END)
    ].copy()

    if df.empty:
        raise ValueError("No historical demand found.")

    df["demand"] = pd.to_numeric(
        df["demand"],
        errors="raise"
    )

    if not np.isfinite(df["demand"]).all():
        raise ValueError("Non-finite historical demand.")

    if (df["demand"] < 0).any():
        raise ValueError("Negative historical demand.")

    history = (
        df.groupby("order_date")["demand"]
        .sum()
        .sort_index()
    )

    calendar = pd.date_range(
        HISTORY_START,
        HISTORY_END,
        freq="D"
    )

    history = history.reindex(
        calendar,
        fill_value=0
    ).astype(float)

    history.index.name = "order_date"

    return history


def recursive_forecast(model, history, horizon=30):

    if horizon < 1:
        raise ValueError("Invalid forecast horizon.")

    if len(history) < 28:
        raise ValueError("At least 28 days are required.")

    history = history.copy().sort_index()

    expected_calendar = pd.date_range(
        history.index.min(),
        history.index.max(),
        freq="D"
    )

    if not history.index.equals(expected_calendar):
        raise ValueError("History is not continuous.")

    if not np.isfinite(history).all():
        raise ValueError("Invalid historical values.")

    results = []

    for _ in range(horizon):

        next_date = (
            history.index[-1]
            + pd.Timedelta(days=1)
        )

        # Add a future row with unknown demand.
        extended = pd.concat([
            history,
            pd.Series(
                [np.nan],
                index=[next_date]
            )
        ])

        feature_frame = extended.to_frame(
            name="demand"
        )

        # Reuse the original training logic.
        feature_frame = add_features(
            feature_frame
        )

        X = feature_frame.loc[
            [next_date],
            FEATURES
        ]

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Invalid features for {next_date}"
            )

        predictions = np.asarray(
            model.predict(X),
            dtype=float
        ).reshape(-1)

        if (
            len(predictions) != 1
            or not np.isfinite(predictions).all()
        ):
            raise ValueError("Invalid model prediction.")

        raw_prediction = float(predictions[0])

        prediction = max(0.0, raw_prediction)

        # Use prediction in subsequent forecasts.
        history.loc[next_date] = prediction

        results.append({
            "order_date": next_date,
            "category": CATEGORY,
            "predicted_demand": prediction
        })

    return pd.DataFrame(results)


def main():

    model, metadata = load_champion()

    history = load_history()

    forecast = recursive_forecast(
        model,
        history,
        horizon=30
    )

    print("\nREGISTRY FORECAST")
    print("-" * 60)
    print(forecast.round(2).to_string(index=False))

    print("\nFORECAST SUMMARY")
    print(f"Model version: {metadata['model_version']}")
    print(f"Historical days: {len(history)}")
    print(f"Forecast days: {len(forecast)}")
    print(
        f"Total demand: "
        f"{forecast['predicted_demand'].sum():.2f}"
    )

    print("\nRegistry inference completed.")


if __name__ == "__main__":
    main()
