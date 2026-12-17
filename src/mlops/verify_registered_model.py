
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd


TRACKING_URI = "http://127.0.0.1:5000"

MODEL_NAME = "OpsPilot-Demand-Forecast"

MODEL_URI = f"models:/{MODEL_NAME}@candidate"

ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURES_PATH = (
    ROOT_DIR / "data" / "processed" / "ml_features.csv"
)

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


def verify_model():

    mlflow.set_tracking_uri(TRACKING_URI)

    print("\nLoading registered model...")
    print(f"Model URI: {MODEL_URI}")

    model = mlflow.pyfunc.load_model(MODEL_URI)

    print("Model loaded successfully.")

    # Load existing feature dataset
    df = pd.read_csv(
        FEATURES_PATH,
        parse_dates=["order_date"]
    )

    df = df.sort_values("order_date")

    # Verify required columns
    missing_columns = [
        column
        for column in FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    # Use five historical rows for smoke testing
    sample = df.tail(5).copy()

    X = sample[FEATURES].copy()

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid input feature values.")

    # Generate predictions
    predictions = np.asarray(
        model.predict(X),
        dtype=float
    ).reshape(-1)

    # Validate output
    if len(predictions) != len(X):
        raise ValueError("Prediction count mismatch.")

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid prediction values.")

    results = pd.DataFrame({
        "date": sample["order_date"].to_numpy(),
        "actual_demand": sample["demand"].to_numpy(),
        "raw_prediction": predictions,
        "forecast_demand": np.maximum(predictions, 0)
    })

    results["absolute_error"] = abs(
        results["actual_demand"]
        - results["forecast_demand"]
    )

    print("\nREGISTRY INFERENCE RESULTS")
    print("-" * 60)

    print(
        results.round(2).to_string(index=False)
    )

    print("\nVERIFICATION CHECKS")
    print("-" * 60)
    print("Model loading: PASSED")
    print("Feature validation: PASSED")
    print("Prediction count: PASSED")
    print("Finite predictions: PASSED")

    print(
        "\nRegistry-based inference completed successfully."
    )


if __name__ == "__main__":
    verify_model()
