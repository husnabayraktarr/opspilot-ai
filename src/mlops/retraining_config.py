
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

MONITORING_REPORT = (
    ROOT_DIR
    / "reports"
    / "monitoring"
    / "monitoring_report.json"
)

RETRAINING_DIR = (
    ROOT_DIR / "reports" / "retraining"
)

DECISION_PATH = (
    RETRAINING_DIR / "retraining_decision.json"
)

HISTORY_PATH = (
    RETRAINING_DIR / "retraining_history.jsonl"
)

MIN_CRITICAL_FEATURES = 2

CALENDAR_FEATURES = [
    "month",
    "day_of_week",
    "is_weekend"
]

DEMAND_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

AUTO_PROMOTION = False
