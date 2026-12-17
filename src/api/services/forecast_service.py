
import hashlib
import io
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

FORECAST_PATH = (
    ROOT / "data/processed/future_forecast.csv"
)

AUDIT_PATH = (
    ROOT / "reports/mlops/forecast_history.jsonl"
)


# ==================================================
# 1. LOAD AND VERIFY PUBLISHED FORECAST
# ==================================================

def load_verified_forecast():

    if not FORECAST_PATH.is_file():
        raise FileNotFoundError(
            "Published forecast is unavailable."
        )

    if not AUDIT_PATH.is_file():
        raise FileNotFoundError(
            "Forecast audit history is unavailable."
        )

    # Read once so that the verified bytes are
    # exactly the bytes used for predictions.

    raw = FORECAST_PATH.read_bytes()

    actual_hash = hashlib.sha256(
        raw
    ).hexdigest()

    history = [
        json.loads(line)
        for line in AUDIT_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    published = [
        record
        for record in history
        if record.get("status") == "published"
    ]

    if not published:
        raise ValueError(
            "No published forecast audit record."
        )

    latest = published[-1]

    if latest.get("forecast_sha256") != actual_hash:
        raise ValueError(
            "Forecast integrity verification failed."
        )

    df = pd.read_csv(io.BytesIO(raw))

    required = {
        "category",
        "order_date",
        "predicted_demand"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            "Invalid forecast schema."
        )

    if len(df) != 30:
        raise ValueError(
            "Expected a 30-day forecast."
        )

    if df["category"].isna().any():
        raise ValueError(
            "Missing forecast category."
        )

    if df["category"].nunique() != 1:
        raise ValueError(
            "Expected a single forecast category."
        )

    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="raise"
    )

    df["predicted_demand"] = pd.to_numeric(
        df["predicted_demand"],
        errors="raise"
    )

    if df["order_date"].isna().any():
        raise ValueError(
            "Missing forecast dates."
        )

    if not df["predicted_demand"].map(
        lambda value: (
            math.isfinite(value)
            and value >= 0
        )
    ).all():
        raise ValueError(
            "Invalid demand predictions."
        )

    df = df.sort_values(
        "order_date"
    ).reset_index(drop=True)

    expected_dates = pd.date_range(
        start=df["order_date"].iloc[0],
        periods=30,
        freq="D"
    )

    if not pd.DatetimeIndex(
        df["order_date"]
    ).equals(expected_dates):
        raise ValueError(
            "Forecast dates are not consecutive."
        )

    start = df["order_date"].min().strftime(
        "%Y-%m-%d"
    )

    end = df["order_date"].max().strftime(
        "%Y-%m-%d"
    )

    if (
        latest.get("forecast_start") != start
        or latest.get("forecast_end") != end
        or latest.get("forecast_horizon") != len(df)
        or latest.get("category") != df["category"].iloc[0]
    ):
        raise ValueError(
            "Forecast audit metadata mismatch."
        )

    if not math.isclose(
        float(df["predicted_demand"].sum()),
        float(latest["total_predicted_demand"]),
        rel_tol=0,
        abs_tol=0.01
    ):
        raise ValueError(
            "Forecast total does not match audit."
        )

    return df, latest


# ==================================================
# 2. FORMAT FORECAST LINEAGE
# ==================================================

def format_lineage(record):

    return {
        "model_name": record["model_name"],
        "model_version": str(
            record["model_version"]
        ),
        "model_uri": record["model_uri"],
        "run_id": record["run_id"],
        "published_at": record["timestamp"],
        "history_end": record["history_end"],
        "history_sha256": record.get(
            "history_sha256"
        ),
        "forecast_sha256": record[
            "forecast_sha256"
        ],
        "lineage_verified": True
    }


# ==================================================
# 3. FORECAST SUMMARY
# ==================================================

def fetch_forecast_summary():

    df, record = load_verified_forecast()

    return {
        "data_type": "historical_simulation",
        "demand_definition": (
            "Historical delivered sales proxy"
        ),
        "category": str(df["category"].iloc[0]),
        "forecast_start": record["forecast_start"],
        "forecast_end": record["forecast_end"],
        "forecast_days": len(df),
        "total_predicted_demand": round(
            float(df["predicted_demand"].sum()),
            2
        ),
        "average_daily_demand": round(
            float(df["predicted_demand"].mean()),
            2
        ),
        "minimum_daily_demand": round(
            float(df["predicted_demand"].min()),
            2
        ),
        "maximum_daily_demand": round(
            float(df["predicted_demand"].max()),
            2
        ),
        "lineage": format_lineage(record)
    }


# ==================================================
# 4. DAILY FORECAST
# ==================================================

def fetch_daily_forecast():

    df, record = load_verified_forecast()

    predictions = [
        {
            "date": row.order_date.strftime(
                "%Y-%m-%d"
            ),
            "predicted_demand": round(
                float(row.predicted_demand),
                2
            )
        }
        for row in df.itertuples(index=False)
    ]

    return {
        "data_type": "historical_simulation",
        "category": str(df["category"].iloc[0]),
        "forecast_days": len(predictions),
        "model_version": str(
            record["model_version"]
        ),
        "lineage_verified": True,
        "predictions": predictions
    }


# ==================================================
# 5. FORECAST LINEAGE
# ==================================================

def fetch_forecast_lineage():

    _, record = load_verified_forecast()

    return format_lineage(record)
