import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

EXPERIMENT_NAME = "OpsPilot-Demand-Forecasting"

MODEL_NAME = "OpsPilot-Demand-Forecast"

RANDOM_STATE = 42

REPORT_DIR = ROOT / "reports/mlops"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)