
import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.mlops.registry_inference import (
    load_champion,
    load_history,
    recursive_forecast,
    HISTORY_PATH,
    CATEGORY
)


ROOT_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports" / "mlops"

STAGING_PATH = (
    PROCESSED_DIR / "registry_forecast.csv"
)

OUTPUT_PATH = (
    PROCESSED_DIR / "future_forecast.csv"
)

BACKTEST_PATH = (
    REPORT_DIR / "recursive_backtest.json"
)

AUDIT_PATH = (
    REPORT_DIR / "forecast_history.jsonl"
)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def validate_forecast(forecast, history):

    expected_columns = [
        "order_date",
        "category",
        "predicted_demand"
    ]

    if list(forecast.columns) != expected_columns:
        raise ValueError("Forecast schema mismatch.")

    if len(forecast) != 30:
        raise ValueError("Expected 30 predictions.")

    if not forecast["category"].eq(CATEGORY).all():
        raise ValueError("Unexpected category.")

    if not np.isfinite(
        forecast["predicted_demand"]
    ).all():
        raise ValueError("Invalid predictions.")

    if (forecast["predicted_demand"] < 0).any():
        raise ValueError("Negative demand.")

    expected_dates = pd.date_range(
        history.index.max() + pd.Timedelta(days=1),
        periods=30
    )

    actual_dates = pd.DatetimeIndex(
        forecast["order_date"]
    )

    if not actual_dates.equals(expected_dates):
        raise ValueError("Forecast date mismatch.")


def check_backtest(metadata):

    if not BACKTEST_PATH.exists():
        raise RuntimeError(
            "Run recursive backtesting first."
        )

    with BACKTEST_PATH.open(
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    if (
        report["model_name"] != metadata["model_name"]
        or report["model_version"]
        != metadata["model_version"]
    ):
        raise RuntimeError(
            "Backtest belongs to a different model."
        )

    if report["forecast_horizon"] != 30:
        raise RuntimeError("Incorrect backtest horizon.")

    if not report["quality_gate_passed"]:
        raise RuntimeError(
            "Recursive forecast quality gate failed."
        )


def main(apply=False):

    model, metadata = load_champion()

    history = load_history()

    forecast = recursive_forecast(
        model,
        history,
        horizon=30
    )

    validate_forecast(forecast, history)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    forecast.to_csv(
        STAGING_PATH,
        index=False
    )

    print("\nFORECAST PIPELINE")
    print("=" * 65)
    print(f"Model version: {metadata['model_version']}")
    print(f"Forecast rows: {len(forecast)}")
    print(f"Staged output: {STAGING_PATH}")
    print("Schema validation: PASSED")
    print("Prediction validation: PASSED")

    if not apply:
        print("\nDRY RUN COMPLETED")
        print("Existing business forecast unchanged.")
        print("Use --apply after reviewing backtest.")
        return

    check_backtest(metadata)

    timestamp = datetime.now(
        timezone.utc
    )

    if OUTPUT_PATH.exists():

        backup = OUTPUT_PATH.with_name(
            "future_forecast_backup_"
            + timestamp.strftime("%Y%m%dT%H%M%S%f")
            + ".csv"
        )

        shutil.copy2(OUTPUT_PATH, backup)

        print(f"Previous forecast backed up: {backup}")

    # Write temporary file, then replace output.
    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    forecast.to_csv(
        temp_path,
        index=False
    )

    os.replace(
        temp_path,
        OUTPUT_PATH
    )

    event = {
        **metadata,
        "timestamp": timestamp.isoformat(),
        "category": CATEGORY,
        "history_end": str(history.index.max().date()),
        "history_sha256": file_hash(HISTORY_PATH),
        "forecast_horizon": 30,
        "forecast_start": str(
            forecast["order_date"].min().date()
        ),
        "forecast_end": str(
            forecast["order_date"].max().date()
        ),
        "total_predicted_demand": float(
            forecast["predicted_demand"].sum()
        ),
        "forecast_sha256": file_hash(OUTPUT_PATH),
        "status": "published"
    }

    with AUDIT_PATH.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(json.dumps(event) + "\n")

    print("\nFORECAST PUBLISHED SUCCESSFULLY")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Audit: {AUDIT_PATH}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true"
    )

    args = parser.parse_args()

    main(apply=args.apply)
