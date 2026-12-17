
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MONITORING_DIR = PROJECT_ROOT / "reports" / "monitoring"


class MonitoringServiceError(Exception):
    pass


def read_json_report(filename):

    path = MONITORING_DIR / filename

    if not path.is_file():
        raise MonitoringServiceError(
            f"Monitoring report unavailable: {filename}"
        )

    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_report(filename):

    path = MONITORING_DIR / filename

    if not path.is_file():
        raise MonitoringServiceError(
            f"Monitoring report unavailable: {filename}"
        )

    df = pd.read_csv(path)

    return json.loads(df.to_json(orient="records"))


def get_monitoring_summary():

    return read_json_report("monitoring_report.json")


def get_drift_report():

    return {
        "feature_drift": read_csv_report(
            "feature_drift.csv"
        ),
        "prediction_drift": read_csv_report(
            "prediction_drift.csv"
        )
    }


def get_performance_report():

    return {
        "performance": read_csv_report(
            "performance_monitoring.csv"
        )
    }
