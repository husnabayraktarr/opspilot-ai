
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.mlops.monitoring_config import (
    FEATURE_PATH,
    REFERENCE_START,
    REFERENCE_END,
    RECENT_START,
    RECENT_END
)


ROOT = Path(__file__).resolve().parents[1]

MONITORING_DIR = ROOT / "reports" / "monitoring"

MLOPS_DIR = ROOT / "reports" / "mlops"

PROCESSED_DIR = ROOT / "data" / "processed"


st.set_page_config(
    page_title="OpsPilot | MLOps Monitoring",
    page_icon="📊",
    layout="wide"
)


def read_json(path):

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_jsonl(path):

    if not path.exists():
        return pd.DataFrame()

    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    return pd.DataFrame(records)


def display_status(status):

    if status == "CRITICAL":
        st.error("CRITICAL")

    elif status == "WARNING":
        st.warning("WARNING")

    else:
        st.success(status)


st.title("OpsPilot AI | MLOps Monitoring")

st.caption(
    "Model health, statistical drift, forecasting "
    "performance and deployment governance"
)

report_path = (
    MONITORING_DIR / "monitoring_report.json"
)

if not report_path.exists():

    st.error(
        "Monitoring report not found. Run "
        "python -m src.mlops.monitor_model first."
    )

    st.stop()


report = read_json(report_path)

backtest_report = read_json(
    MLOPS_DIR / "recursive_backtest.json"
)

feature_drift = pd.read_csv(
    MONITORING_DIR / "feature_drift.csv"
)

performance = pd.read_csv(
    MONITORING_DIR / "performance_monitoring.csv"
)

prediction_drift = pd.read_csv(
    MONITORING_DIR / "prediction_drift.csv"
)

backtest = pd.read_csv(
    MLOPS_DIR / "recursive_backtest.csv",
    parse_dates=["order_date"]
)

forecast = pd.read_csv(
    PROCESSED_DIR / "future_forecast.csv",
    parse_dates=["order_date"]
)

features = pd.read_csv(
    FEATURE_PATH,
    parse_dates=["order_date"]
)

deployment_history = read_jsonl(
    MLOPS_DIR / "deployment_history.jsonl"
)

forecast_history = read_jsonl(
    MLOPS_DIR / "forecast_history.jsonl"
)


st.sidebar.header("Model information")

st.sidebar.write(
    "Model:", report["model_name"]
)

st.sidebar.write(
    "Version:", report["model_version"]
)

st.sidebar.write(
    "Mode:", report["monitoring_mode"]
)

st.sidebar.caption(
    f"Report generated: {report['timestamp']}"
)

if st.sidebar.button("Refresh reports"):
    st.rerun()

st.warning(
    "Historical monitoring demonstration. "
    "Live production performance is unavailable."
)


overview, drift, predictions, metrics, audit = st.tabs([
    "Model Health",
    "Feature Drift",
    "Prediction Drift",
    "Model Performance",
    "Deployment & Audit"
])


# --------------------------------------------------
# TAB 1: MODEL HEALTH
# --------------------------------------------------

with overview:

    st.subheader("Model health overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Model version",
        report["model_version"]
    )

    c2.metric(
        "Critical features",
        int(
            feature_drift["status"]
            .eq("CRITICAL").sum()
        )
    )

    c3.metric(
        "Recursive MAE",
        round(
            backtest_report["model_metrics"]["mae"],
            2
        )
    )

    c4.metric(
        "Baseline improvement",
        f"{backtest_report['mae_improvement_pct']:.2f}%"
    )

    st.subheader("Overall monitoring status")

    display_status(report["overall_status"])

    st.write(report["recommended_action"])

    st.subheader("Data quality and integrity")

    checks = pd.DataFrame([
        {
            "check": name,
            "status": "PASS" if passed else "FAIL"
        }
        for name, passed
        in report["data_quality"].items()
    ])

    st.dataframe(
        checks,
        hide_index=True,
        width="stretch"
    )

    st.subheader("Monitoring summary")

    st.dataframe(
        feature_drift[
            ["feature", "psi", "status"]
        ],
        hide_index=True,
        width="stretch"
    )


# --------------------------------------------------
# TAB 2: FEATURE DRIFT
# --------------------------------------------------

with drift:

    st.subheader("Feature distribution monitoring")

    st.caption(
        "PSI warning threshold: 0.10 | "
        "Critical threshold: 0.25"
    )

    st.bar_chart(
        feature_drift.set_index("feature")["psi"]
    )

    st.dataframe(
        feature_drift.round(4),
        hide_index=True,
        width="stretch"
    )

    st.subheader("Investigate individual features")

    selected_feature = st.selectbox(
        "Select feature",
        feature_drift["feature"].tolist()
    )

    selected = feature_drift[
        feature_drift["feature"]
        == selected_feature
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "PSI",
        f"{selected['psi']:.4f}"
    )

    c2.metric(
        "Reference mean",
        f"{selected['reference_mean']:.2f}"
    )

    c3.metric(
        "Recent mean",
        f"{selected['recent_mean']:.2f}"
    )

    display_status(selected["status"])

    reference = features[
        features["order_date"].between(
            REFERENCE_START,
            REFERENCE_END
        )
    ]

    recent = features[
        features["order_date"].between(
            RECENT_START,
            RECENT_END
        )
    ]

    st.caption(
        f"Reference: {REFERENCE_START} to "
        f"{REFERENCE_END}"
    )

    st.caption(
        f"Recent: {RECENT_START} to {RECENT_END}"
    )

    reference_values = reference[
        selected_feature
    ].reset_index(drop=True)

    recent_values = recent[
        selected_feature
    ].reset_index(drop=True)

    # Common histogram bins for both samples.
    import numpy as np

    combined = pd.concat([
        reference_values,
        recent_values
    ])

    bins = np.histogram_bin_edges(
        combined,
        bins=10
    )

    ref_counts, _ = np.histogram(
        reference_values,
        bins=bins
    )

    recent_counts, _ = np.histogram(
        recent_values,
        bins=bins
    )

    distribution = pd.DataFrame({
        "bin": [
            f"{bins[i]:.2f} – {bins[i+1]:.2f}"
            for i in range(len(bins) - 1)
        ],
        "Reference": (
            ref_counts / len(reference_values)
        ),
        "Recent": (
            recent_counts / len(recent_values)
        )
    })

    st.bar_chart(
        distribution.set_index("bin")
    )

    st.caption(
        "Normalized histogram proportions using "
        "shared bins."
    )

    st.subheader("Historical feature trend")

    st.line_chart(
        features.set_index("order_date")[
            selected_feature
        ]
    )

    if selected_feature in [
        "month",
        "day_of_week",
        "is_weekend"
    ]:

        st.info(
            "Calendar-related drift is diagnostic "
            "and does not independently trigger "
            "retraining."
        )


# --------------------------------------------------
# TAB 3: PREDICTION DRIFT
# --------------------------------------------------

with predictions:

    st.subheader("Prediction distribution monitoring")

    row = prediction_drift.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Prediction PSI",
        f"{row['psi']:.4f}"
    )

    c2.metric(
        "Reference mean",
        f"{row['reference_mean']:.2f}"
    )

    c3.metric(
        "Recent mean",
        f"{row['recent_mean']:.2f}"
    )

    display_status(row["status"])

    st.subheader("Published 30-day forecast")

    st.line_chart(
        forecast.set_index("order_date")[
            "predicted_demand"
        ]
    )

    st.metric(
        "Total forecast demand",
        f"{forecast['predicted_demand'].sum():.2f}"
    )

    st.dataframe(
        prediction_drift.round(4),
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Prediction drift indicates a change in "
        "model outputs, not necessarily a change "
        "in prediction accuracy."
    )


# --------------------------------------------------
# TAB 4: MODEL PERFORMANCE
# --------------------------------------------------

with metrics:

    st.subheader("Recursive forecast evaluation")

    model_metrics = backtest_report[
        "model_metrics"
    ]

    baseline_metrics = backtest_report[
        "baseline_metrics"
    ]

    comparison = pd.DataFrame([
        {
            "Model": "Champion",
            **model_metrics
        },
        {
            "Model": "Weekly Naive",
            **baseline_metrics
        }
    ])

    st.dataframe(
        comparison.round(2),
        hide_index=True,
        width="stretch"
    )

    selected_metric = st.selectbox(
        "Performance metric",
        ["mae", "rmse", "wape"]
    )

    metric_data = performance[
        performance["metric"]
        == selected_metric
    ].copy()

    st.bar_chart(
        metric_data.set_index(
            "forecast_origin"
        )[["reference", "observed"]]
    )

    st.subheader("Actual vs. predicted demand")

    origins = backtest[
        "forecast_origin"
    ].unique().tolist()

    origin = st.selectbox(
        "Forecast origin",
        origins
    )

    window = backtest[
        backtest["forecast_origin"] == origin
    ]

    st.line_chart(
        window.set_index("order_date")[[
            "actual_demand",
            "model_prediction",
            "baseline_prediction"
        ]]
    )

    st.subheader("Performance monitoring details")

    st.dataframe(
        performance.round(4),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "These windows are part of the historical "
        "backtest reference, not independent "
        "production observations."
    )


# --------------------------------------------------
# TAB 5: DEPLOYMENT AND AUDIT
# --------------------------------------------------

with audit:

    st.subheader("Model deployment history")

    if deployment_history.empty:

        st.info("No deployment records available.")

    else:

        columns = [
            col for col in [
                "timestamp",
                "action",
                "model_name",
                "candidate_version",
                "previous_champion",
                "new_champion",
                "status"
            ]
            if col in deployment_history.columns
        ]

        st.dataframe(
            deployment_history[columns],
            hide_index=True,
            width="stretch"
        )

    st.subheader("Forecast publishing history")

    if forecast_history.empty:

        st.info("No forecast records available.")

    else:

        st.dataframe(
            forecast_history,
            hide_index=True,
            width="stretch"
        )

    st.subheader("Latest monitoring report")

    with st.expander("View complete JSON report"):

        st.json(report)

    st.download_button(
        "Download monitoring report",
        data=json.dumps(report, indent=2),
        file_name="monitoring_report.json",
        mime="application/json"
    )


st.divider()

st.caption(
    "OpsPilot AI | Data Engineering · "
    "Machine Learning · MLOps · Applied AI"
)
