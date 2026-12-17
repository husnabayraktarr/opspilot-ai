
import math
import os

from datetime import datetime, timezone

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_NAME = "OpsPilot-Demand-Forecast"

MODEL_ALIASES = [
    "champion",
    "candidate",
    "previous_champion"
]


# ==================================================
# 1. CREATE MLFLOW CLIENT
# ==================================================

def get_mlflow_client():

    return MlflowClient(
        tracking_uri=TRACKING_URI
    )


# ==================================================
# 2. FORMAT TIMESTAMPS
# ==================================================

def format_timestamp(timestamp):

    if timestamp is None:
        return None

    return datetime.fromtimestamp(
        timestamp / 1000,
        tz=timezone.utc
    ).isoformat()


# ==================================================
# 3. RESOLVE MODEL ALIASES
# ==================================================

def resolve_aliases(client):

    aliases = {}

    for alias in MODEL_ALIASES:

        try:

            version = (
                client.get_model_version_by_alias(
                    MODEL_NAME,
                    alias
                )
            )

            aliases[alias] = str(
                version.version
            )

        except MlflowException as error:

            message = str(error).lower()

            if (
                "alias" in message
                and "not found" in message
            ):
                aliases[alias] = None

            else:
                raise

    return aliases


# ==================================================
# 4. CHAMPION MODEL METADATA
# ==================================================

def fetch_champion_model():

    client = get_mlflow_client()

    model = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    if model.status != "READY":
        raise ValueError(
            "Champion model is not ready."
        )

    run = client.get_run(model.run_id)

    metrics = {
        key: float(value)
        for key, value in run.data.metrics.items()
        if math.isfinite(value)
    }

    return {
        "model_name": MODEL_NAME,
        "model_version": str(model.version),
        "alias": "champion",
        "model_status": model.status,
        "model_uri": (
            f"models:/{MODEL_NAME}/{model.version}"
        ),
        "run_id": model.run_id,
        "experiment_id": run.info.experiment_id,
        "training_status": run.info.status,
        "created_at": format_timestamp(
            model.creation_timestamp
        ),
        "parameters": dict(run.data.params),
        "metrics": metrics
    }


# ==================================================
# 5. REGISTERED MODEL VERSION HISTORY
# ==================================================

def fetch_model_versions():

    client = get_mlflow_client()

    aliases = resolve_aliases(client)

    versions = client.search_model_versions(
        filter_string=f"name = '{MODEL_NAME}'"
    )

    results = []

    for version in versions:

        version_number = str(
            version.version
        )

        assigned_aliases = [
            alias
            for alias, target in aliases.items()
            if target == version_number
        ]

        results.append({
            "version": version_number,
            "status": version.status,
            "run_id": version.run_id,
            "aliases": assigned_aliases,
            "created_at": format_timestamp(
                version.creation_timestamp
            ),
            "model_uri": (
                f"models:/{MODEL_NAME}/"
                f"{version_number}"
            )
        })

    results.sort(
        key=lambda item: int(item["version"]),
        reverse=True
    )

    return {
        "model_name": MODEL_NAME,
        "total_versions": len(results),
        "aliases": aliases,
        "versions": results
    }
