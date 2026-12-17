
import hashlib
import time

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.models import infer_signature
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from src.mlops.config import (
    ROOT,
    TRACKING_URI,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    REPORT_DIR
)

DATA_PATH = ROOT / "data/processed/ml_features.csv"

TARGET = "demand"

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


def load_data():

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["order_date"]
    )

    df = df.sort_values(
        "order_date"
    ).reset_index(drop=True)

    if df["order_date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        df[FEATURES + [TARGET]].to_numpy()
    ).all():
        raise ValueError("Non-finite values detected.")

    if (df[TARGET] < 0).any():
        raise ValueError("Negative demand detected.")

    if not df["order_date"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Missing calendar dates.")

    # Rebuild rolling features from past demand only.
    # This prevents current-day target leakage.
    for window in [7, 28]:

        df[f"rolling_mean_{window}"] = (
            df[TARGET]
            .shift(1)
            .rolling(window)
            .mean()
        )

    for lag in [1, 7, 14, 28]:

        df[f"lag_{lag}"] = df[TARGET].shift(lag)

    df = df.dropna(
        subset=FEATURES
    ).reset_index(drop=True)

    return df


def split_data(df):

    train_end = int(len(df) * 0.70)
    val_end = int(len(df) * 0.85)

    train = df.iloc[:train_end].copy()
    validation = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    return train, validation, test


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    denominator = np.abs(actual).sum()

    wape = (
        np.abs(actual - predicted).sum()
        / denominator * 100
        if denominator > 0
        else None
    )

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse)
    }

    if wape is not None:
        metrics["wape"] = float(wape)

    return metrics


def log_metrics(metrics, prefix):

    for name, value in metrics.items():

        mlflow.log_metric(
            f"{prefix}_{name}",
            value
        )


def log_dataset_info(train, validation, test):

    for name, dataset in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        mlflow.log_param(
            f"{name}_rows",
            len(dataset)
        )

        mlflow.log_param(
            f"{name}_start",
            str(dataset["order_date"].min().date())
        )

        mlflow.log_param(
            f"{name}_end",
            str(dataset["order_date"].max().date())
        )

    fingerprint = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    mlflow.log_param(
        "source_dataset_sha256",
        fingerprint
    )

    mlflow.log_param(
        "validation_strategy",
        "chronological_70_15_15"
    )

    mlflow.log_param(
        "forecast_horizon_days",
        1
    )

    mlflow.log_dict(
        {
            "features": FEATURES,
            "target": TARGET,
            "rolling_features_shifted": True
        },
        "feature_config.json"
    )


def get_models():

    return {
        "Linear_Regression": LinearRegression(),

        "Random_Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=2
        ),

        "Gradient_Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    }


def main():

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()

    train, validation, test = split_data(df)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    print("\nDataset rows:", len(df))
    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))

    results = []
    candidates = {}

    # ---------------------------------
    # 1. Weekly naive baseline
    # ---------------------------------

    with mlflow.start_run(
        run_name="Weekly_Naive_Baseline"
    ) as run:

        log_dataset_info(
            train, validation, test
        )

        mlflow.set_tag(
            "run_type", "model_comparison"
        )

        mlflow.log_param(
            "algorithm", "weekly_naive"
        )

        predictions = validation["lag_7"]

        metrics = calculate_metrics(
            y_val, predictions
        )

        log_metrics(metrics, "val")

        results.append({
            "model": "Weekly_Naive_Baseline",
            "run_id": run.info.run_id,
            **metrics
        })

    # ---------------------------------
    # 2. Train machine learning models
    # ---------------------------------

    for model_name, model in get_models().items():

        print(f"\nTraining {model_name}...")

        with mlflow.start_run(
            run_name=model_name
        ) as run:

            log_dataset_info(
                train, validation, test
            )

            mlflow.set_tag(
                "run_type", "model_comparison"
            )

            mlflow.log_param(
                "algorithm", model_name
            )

            mlflow.log_params(
                model.get_params()
            )

            start = time.perf_counter()

            model.fit(X_train, y_train)

            training_time = (
                time.perf_counter() - start
            )

            start = time.perf_counter()

            predictions = np.maximum(
                model.predict(X_val), 0
            )

            prediction_time = (
                time.perf_counter() - start
            )

            metrics = calculate_metrics(
                y_val, predictions
            )

            log_metrics(metrics, "val")

            mlflow.log_metric(
                "training_seconds",
                training_time
            )

            mlflow.log_metric(
                "prediction_seconds",
                prediction_time
            )

            signature = infer_signature(
                X_train,
                model.predict(X_train)
            )

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=X_train.head(5),
                serialization_format="skops",
                skops_trusted_types=[
                "sklearn.tree._tree.Tree"
    ]
)

            prediction_df = pd.DataFrame({
                "order_date": validation["order_date"],
                "actual": y_val,
                "predicted": predictions
            })

            mlflow.log_text(
                prediction_df.to_csv(index=False),
                "validation_predictions.csv"
            )

            if hasattr(model, "feature_importances_"):

                importance = pd.DataFrame({
                    "feature": FEATURES,
                    "importance": model.feature_importances_
                })

                mlflow.log_text(
                    importance.to_csv(index=False),
                    "feature_importance.csv"
                )

            results.append({
                "model": model_name,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                **metrics
            })

            candidates[model_name] = model

            print(
                f"Validation MAE: {metrics['mae']:.4f}"
            )

    # ---------------------------------
    # 3. Compare validation performance
    # ---------------------------------

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "mae"
    ).reset_index(drop=True)

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(
        comparison[
            ["model", "mae", "rmse", "wape"]
        ].to_string(index=False)
    )

    best = comparison.iloc[0]

    print("\nBest validation model:", best["model"])

    # ---------------------------------
    # 4. Evaluate selected model on test
    # ---------------------------------

    if best["model"] == "Weekly_Naive_Baseline":

        test_predictions = test["lag_7"]

    else:

        selected_model = candidates[best["model"]]

        test_predictions = np.maximum(
            selected_model.predict(test[FEATURES]),
            0
        )

    test_metrics = calculate_metrics(
        test[TARGET],
        test_predictions
    )

    with mlflow.start_run(
        run_id=best["run_id"]
    ):

        log_metrics(test_metrics, "test")

        mlflow.set_tag(
            "selection_status",
            "validation_winner"
        )

    print("\nHELD-OUT TEST RESULTS")

    for name, value in test_metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nExperiment tracking completed.")

    print(
        "Report:",
        REPORT_DIR / "model_comparison.csv"
    )


if __name__ == "__main__":
    main()
