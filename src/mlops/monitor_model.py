
import hashlib
import json

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.mlops.backtest_forecast import (
    calculate_metrics
)

from src.mlops.detect_drift import (
    detect_feature_drift,
    compare_distributions
)

from src.mlops.registry_inference import (
    HISTORY_PATH,
    CATEGORY
)

from src.mlops.monitoring_config import (
    REPORT_DIR,
    BACKTEST_PATH,
    BACKTEST_REPORT_PATH,
    FORECAST_PATH,
    FORECAST_AUDIT_PATH,
    PERFORMANCE_WARNING_RATIO,
    PERFORMANCE_CRITICAL_RATIO
)


def read_json(path):

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def latest_forecast_event():

    lines = FORECAST_AUDIT_PATH.read_text(
        encoding="utf-8"
    ).splitlines()

    events = [
        json.loads(line)
        for line in lines
        if line.strip()
    ]

    published = [
        event for event in events
        if event["status"] == "published"
    ]

    if not published:
        raise ValueError(
            "No published forecast found."
        )

    return published[-1]


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def validate_published_forecast(event):

    df = pd.read_csv(
        FORECAST_PATH,
        parse_dates=["order_date"]
    )

    required = [
        "order_date",
        "category",
        "predicted_demand"
    ]

    if list(df.columns) != required:
        raise ValueError(
            "Forecast schema mismatch."
        )

    predictions = df["predicted_demand"]

    expected_dates = pd.date_range(
        event["forecast_start"],
        event["forecast_end"],
        freq="D"
    )

    checks = {
        "schema_valid": True,
        "row_count_valid": len(df) == 30,
        "category_valid": bool(
            df["category"].eq(CATEGORY).all()
        ),
        "dates_valid": bool(
            pd.DatetimeIndex(
                df["order_date"]
            ).equals(expected_dates)
        ),
        "finite_predictions": bool(
            np.isfinite(predictions).all()
        ),
        "nonnegative_predictions": bool(
            (predictions >= 0).all()
        ),
        "forecast_hash_valid": (
            file_hash(FORECAST_PATH)
            == event["forecast_sha256"]
        ),
        "history_hash_valid": (
            file_hash(HISTORY_PATH)
            == event["history_sha256"]
        )
    }

    return df, checks


def performance_status(actual, reference):

    if reference <= 0:
        return (
            "HEALTHY"
            if actual == 0
            else "CRITICAL"
        )

    ratio = actual / reference

    if ratio >= PERFORMANCE_CRITICAL_RATIO:
        return "CRITICAL"

    if ratio >= PERFORMANCE_WARNING_RATIO:
        return "WARNING"

    return "HEALTHY"


def monitor_performance(backtest, reference):

    results = []

    for origin, window in backtest.groupby(
        "forecast_origin"
    ):

        metrics = calculate_metrics(
            window["actual_demand"],
            window["model_prediction"]
        )

        for metric in ["mae", "rmse", "wape"]:

            actual = metrics[metric]
            baseline = reference[metric]

            if actual is None or baseline is None:
                status = "UNAVAILABLE"
            else:
                status = performance_status(
                    actual,
                    baseline
                )

            results.append({
                "forecast_origin": str(origin),
                "metric": metric,
                "reference": baseline,
                "observed": actual,
                "status": status
            })

    return pd.DataFrame(results)


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    event = latest_forecast_event()

    forecast, quality_checks = (
        validate_published_forecast(event)
    )

    if not all(quality_checks.values()):

        print("\nDATA QUALITY: CRITICAL")
        print(json.dumps(
            quality_checks,
            indent=2
        ))

        raise RuntimeError(
            "Published forecast failed validation."
        )

    backtest_report = read_json(
        BACKTEST_REPORT_PATH
    )

    for key in [
        "model_name",
        "model_version",
        "run_id"
    ]:

        if backtest_report[key] != event[key]:
            raise ValueError(
                "Forecast and backtest "
                "model lineage mismatch."
            )

    backtest = pd.read_csv(BACKTEST_PATH)

    if len(backtest) != backtest_report[
        "evaluated_predictions"
    ]:
        raise ValueError(
            "Backtest row count mismatch."
        )

    reference = backtest_report[
        "model_metrics"
    ]

    feature_drift = detect_feature_drift()

    prediction_drift = compare_distributions(
        backtest["model_prediction"],
        forecast["predicted_demand"],
        "predicted_demand"
    )

    performance = monitor_performance(
        backtest,
        reference
    )

    # Calendar changes are diagnostic only.
    calendar_features = [
        "day_of_week",
        "month",
        "is_weekend"
    ]

    actionable_drift = feature_drift[
        ~feature_drift["feature"].isin(
            calendar_features
        )
    ]

    statuses = (
        actionable_drift["status"].tolist()
        + [prediction_drift["status"]]
        + performance["status"].tolist()
    )

    if "CRITICAL" in statuses:
        overall_status = "CRITICAL"

    elif (
        "WARNING" in statuses
        or "UNAVAILABLE" in statuses
    ):
        overall_status = "WARNING"

    else:
        overall_status = "HEALTHY"

    feature_drift.to_csv(
        REPORT_DIR / "feature_drift.csv",
        index=False
    )

    performance.to_csv(
        REPORT_DIR / "performance_monitoring.csv",
        index=False
    )

    pd.DataFrame([
        prediction_drift
    ]).to_csv(
        REPORT_DIR / "prediction_drift.csv",
        index=False
    )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": event["model_name"],
        "model_version": event["model_version"],
        "monitoring_mode": "historical_replay",
        "data_quality": quality_checks,
        "feature_drift": (
            feature_drift.to_dict(
                orient="records"
            )
        ),
        "prediction_drift": prediction_drift,
        "performance_monitoring": (
            performance.to_dict(
                orient="records"
            )
        ),
        "live_performance_available": False,
        "overall_status": overall_status,
        "recommended_action": (
            "Continue monitoring."
            if overall_status == "HEALTHY"
            else "Investigate monitoring alerts."
        )
    }

    with (
        REPORT_DIR / "monitoring_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    with (
        REPORT_DIR / "monitoring_history.jsonl"
    ).open("a", encoding="utf-8") as file:

        file.write(
            json.dumps(
                report,
                allow_nan=False
            ) + "\n"
        )

    print("\nOPSPILOT MODEL MONITORING")
    print("=" * 75)

    print(
        f"Model version: "
        f"{event['model_version']}"
    )

    print("Mode: Historical replay")

    print("\nDATA QUALITY")
    print("-" * 75)

    for name, passed in quality_checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    print("\nFEATURE DRIFT")
    print("-" * 75)

    print(
        feature_drift[
            ["feature", "psi", "status"]
        ].round(4).to_string(index=False)
    )

    print("\nPREDICTION DRIFT")
    print("-" * 75)

    print(
        f"PSI: "
        f"{prediction_drift['psi']:.4f}"
    )

    print(
        f"Status: "
        f"{prediction_drift['status']}"
    )

    print("\nPERFORMANCE MONITORING")
    print("-" * 75)

    print(
        performance.round(4)
        .to_string(index=False)
    )

    print("\nOVERALL STATUS:", overall_status)

    print(
        "Live performance: unavailable "
        "(historical demonstration)"
    )

    print(
        "Recommended action:",
        report["recommended_action"]
    )

    print(f"\nReports saved: {REPORT_DIR}")


if __name__ == "__main__":
    main()
