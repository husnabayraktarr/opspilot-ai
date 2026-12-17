
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports" / "monitoring"

FEATURE_PATH = PROCESSED_DIR / "ml_features.csv"

BACKTEST_PATH = (
    ROOT_DIR / "reports" / "mlops"
    / "recursive_backtest.csv"
)

BACKTEST_REPORT_PATH = (
    ROOT_DIR / "reports" / "mlops"
    / "recursive_backtest.json"
)

FORECAST_PATH = (
    PROCESSED_DIR / "future_forecast.csv"
)

FORECAST_AUDIT_PATH = (
    ROOT_DIR / "reports" / "mlops"
    / "forecast_history.jsonl"
)

REFERENCE_START = "2017-02-26"
REFERENCE_END = "2018-02-24"

RECENT_START = "2018-07-02"
RECENT_END = "2018-07-31"

PSI_WARNING = 0.10
PSI_CRITICAL = 0.25

KS_ALPHA = 0.05

PERFORMANCE_WARNING_RATIO = 1.20
PERFORMANCE_CRITICAL_RATIO = 1.50

MIN_SAMPLE_SIZE = 30
