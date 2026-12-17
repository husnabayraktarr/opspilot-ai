
import math

import mlflow
from mlflow import MlflowClient


TRACKING_URI = "http://127.0.0.1:5000"

REGISTERED_MODEL_NAME = "OpsPilot-Demand-Forecast"

MODEL_ID = "m-df93305393c3443b842f9eecdb5ec08a"

RUN_ID = "5201271df16f4c2a9f16d029689d6893"

MODEL_URI = f"models:/{MODEL_ID}"


def register_model():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    # 1. Verify the selected training run
    run = client.get_run(RUN_ID)

    if run.info.status != "FINISHED":
        raise RuntimeError("Training run did not finish.")

    logged_model = client.get_logged_model(MODEL_ID)

    if logged_model.source_run_id != RUN_ID:
        raise RuntimeError("Model and source run do not match.")

    metrics = run.data.metrics

    required_metrics = [
        "val_mae",
        "val_rmse",
        "val_wape",
        "test_mae",
        "test_rmse",
        "test_wape"
    ]

    for metric in required_metrics:
        if metric not in metrics:
            raise ValueError(f"Missing metric: {metric}")

        if not math.isfinite(metrics[metric]):
            raise ValueError(f"Invalid metric: {metric}")

    print("\nMODEL VALIDATION")
    print("-" * 60)

    for metric in required_metrics:
        print(f"{metric}: {metrics[metric]:.4f}")

    # 2. Check for an existing registered version
    existing_versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    matching_versions = [
        version
        for version in existing_versions
        if version.source == MODEL_URI
        or getattr(version, "model_id", None) == MODEL_ID
    ]

    if matching_versions:
        model_version = max(
            matching_versions,
            key=lambda version: int(version.version)
        )

        print("\nModel already registered.")

    else:
        # 3. Register the logged model
        model_version = mlflow.register_model(
            model_uri=MODEL_URI,
            name=REGISTERED_MODEL_NAME
        )

    version = str(model_version.version)

    # 4. Add model documentation
    client.update_registered_model(
        name=REGISTERED_MODEL_NAME,
        description=(
            "OpsPilot AI demand forecasting model trained "
            "on historical Olist e-commerce demand data. "
            "Used for inventory risk and replenishment "
            "decision support."
        )
    )

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version,
        description=(
            "Linear Regression selected using chronological "
            "training, validation and held-out test datasets. "
            "Designed for one-day-ahead demand forecasting."
        )
    )

    # 5. Add metadata tags
    tags = {
        "algorithm": "Linear_Regression",
        "project": "OpsPilot_AI",
        "use_case": "demand_forecasting",
        "environment": "local",
        "forecast_horizon_days": "1",
        "validation_strategy": "chronological_70_15_15",
        "source_run_id": RUN_ID,
        "source_model_id": MODEL_ID,
        "validation_mae": str(metrics["val_mae"]),
        "test_mae": str(metrics["test_mae"]),
        "deployment_status": "candidate"
    }

    for key, value in tags.items():

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=version,
            key=key,
            value=value
        )

    # 6. Assign a candidate alias
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="candidate",
        version=version
    )

    print("\nMODEL REGISTRATION SUCCESSFUL")
    print("-" * 60)
    print(f"Model name: {REGISTERED_MODEL_NAME}")
    print(f"Version: {version}")
    print(f"Algorithm: Linear Regression")
    print(f"Source model: {MODEL_ID}")
    print(f"Source run: {RUN_ID}")
    print("Alias: candidate")
    print(f"Validation MAE: {metrics['val_mae']:.4f}")
    print(f"Test MAE: {metrics['test_mae']:.4f}")

    print("\nRegistry URI:")
    print(f"models:/{REGISTERED_MODEL_NAME}@candidate")


if __name__ == "__main__":
    register_model()
