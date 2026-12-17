
import math
from pathlib import Path


import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "OpsPilot-Demand-Forecast"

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

THRESHOLDS = {
    "val_mae": 6.5,
    "val_wape": 30.0,
    "test_mae": 8.0,
    "test_rmse": 10.0,
    "test_wape": 35.0
}


def get_client():

    mlflow.set_tracking_uri(TRACKING_URI)

    return MlflowClient()


def get_alias(client, alias):
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version_by_alias(
            MODEL_NAME,
            alias
        )

    except MlflowException as e:
        message = str(e).lower()

        if "alias" in message and "not found" in message:
            return None

        raise


def evaluate_candidate(client, candidate):

    checks = []

    def add_check(name, passed, details):

        checks.append({
            "check": name,
            "passed": bool(passed),
            "details": str(details)
        })

    # 1. Registered model status
    add_check(
        "model_ready",
        candidate.status == "READY",
        candidate.status
    )

    # 2. Source training run
    run = client.get_run(candidate.run_id)

    add_check(
        "training_completed",
        run.info.status == "FINISHED",
        run.info.status
    )

    metrics = run.data.metrics

    # 3. Accuracy thresholds
    for metric, threshold in THRESHOLDS.items():

        value = metrics.get(metric)

        passed = (
            value is not None
            and math.isfinite(value)
            and 0 <= value <= threshold
        )

        add_check(
            metric,
            passed,
            f"Actual={value}, Maximum={threshold}"
        )

    # 4. Compare against current champion
    champion = get_alias(client, "champion")

    if champion is not None:

        champion_run = client.get_run(
            champion.run_id
        )

        champion_mae = champion_run.data.metrics.get(
            "val_mae"
        )

        candidate_mae = metrics.get("val_mae")

        comparison_keys = [
            "source_dataset_sha256",
            "validation_start",
            "validation_end",
            "forecast_horizon_days"
        ]

        comparable = all(
            run.data.params.get(key) is not None
            and run.data.params.get(key)
            == champion_run.data.params.get(key)
            for key in comparison_keys
        )

        add_check(
            "comparable_evaluation",
            comparable,
            "Same dataset, validation period and horizon"
        )

        add_check(
            "champion_comparison",
            comparable
            and candidate_mae is not None
            and champion_mae is not None
            and math.isfinite(candidate_mae)
            and math.isfinite(champion_mae)
            and candidate_mae <= champion_mae,
            (
                f"Candidate MAE={candidate_mae}, "
                f"Champion MAE={champion_mae}"
            )
        )

    # 5. Model inference smoke test
    try:

        model_uri = (
            f"models:/{MODEL_NAME}/{candidate.version}"
        )

        model = mlflow.pyfunc.load_model(model_uri)

        df = pd.read_csv(
            FEATURES_PATH,
            parse_dates=["order_date"]
        )

        sample = (
            df.sort_values("order_date")
            .tail(10)
        )

        X = sample[FEATURES].copy()

        if len(X) != 10:
            raise ValueError("Insufficient test rows.")

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():
            raise ValueError("Invalid input features.")

        predictions = np.asarray(
            model.predict(X),
            dtype=float
        ).reshape(-1)

        add_check(
            "prediction_count",
            len(predictions) == len(X),
            f"Predictions={len(predictions)}"
        )

        add_check(
            "finite_predictions",
            np.isfinite(predictions).all(),
            "Predictions must be finite"
        )

        add_check(
            "nonnegative_predictions",
            (predictions >= 0).all(),
            "Demand cannot be negative"
        )

    except Exception as error:

        add_check(
            "inference_smoke_test",
            False,
            str(error)
        )

    return checks


def print_checks(checks):

    print("\nMODEL QUALITY GATES")
    print("-" * 70)

    for check in checks:

        status = "PASS" if check["passed"] else "FAIL"

        print(
            f"[{status}] {check['check']}: "
            f"{check['details']}"
        )

    passed = all(
        check["passed"] for check in checks
    )

    print("-" * 70)

    print(
        "OVERALL RESULT:",
        "PASSED" if passed else "FAILED"
    )

    return passed


def main():

    client = get_client()

    candidate = get_alias(client, "candidate")

    if candidate is None:
        raise RuntimeError("No candidate model found.")

    checks = evaluate_candidate(client, candidate)

    if not print_checks(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
