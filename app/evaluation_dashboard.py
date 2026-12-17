
import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports/evaluation"


st.set_page_config(
    page_title="OpsPilot AI Evaluation",
    page_icon="📊",
    layout="wide"
)

st.title("OpsPilot AI — Evaluation Center")

st.caption(
    "AI quality monitoring, retrieval performance "
    "and automated evaluation"
)


summary_path = REPORT_DIR / "agent_summary.json"
results_path = REPORT_DIR / "agent_results.csv"


if not summary_path.exists() or not results_path.exists():

    st.warning(
        "No evaluation reports found. "
        "Run evaluate_agent.py first."
    )

    st.stop()


summary = json.loads(
    summary_path.read_text(encoding="utf-8")
)

results = pd.read_csv(results_path)

results["passed"] = (
    results["passed"]
    .astype(str)
    .str.lower()
    .eq("true")
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total test cases",
    summary["total_cases"]
)

c2.metric(
    "Overall pass rate",
    f"{summary['overall_pass_rate']:.1%}"
)

c3.metric(
    "Failed cases",
    summary["failed_cases"]
)

c4.metric(
    "Average latency",
    f"{summary['mean_latency_seconds']:.2f}s"
)


st.divider()

st.subheader("AI Quality Metrics")

metric_names = {
    "numerical_check_pass_rate": "Numerical checks",
    "concept_check_pass_rate": "Concept checks",
    "citation_presence_rate": "Citation presence",
    "forbidden_phrase_check_pass_rate": "Safety phrase checks"
}

metrics = pd.DataFrame([
    {
        "Metric": label,
        "Pass rate (%)": summary[key] * 100
    }
    for key, label in metric_names.items()
    if summary.get(key) is not None
])

if not metrics.empty:

    st.bar_chart(
        metrics.set_index("Metric")
    )


st.subheader("Performance by Test Category")

category_results = (
    results.groupby("category")["passed"]
    .mean()
    .mul(100)
    .reset_index(name="Pass rate (%)")
)

st.bar_chart(
    category_results.set_index("category")
)


st.subheader("Response Latency")

st.bar_chart(
    results.set_index("id")["latency_seconds"]
)


st.subheader("Failed Evaluation Cases")

failed = results[~results["passed"]]

if failed.empty:

    st.success("All evaluation cases passed.")

else:

    st.dataframe(
        failed[
            [
                "id",
                "category",
                "question",
                "missing_numbers",
                "missing_concepts",
                "missing_sources"
            ]
        ],
        hide_index=True
    )

    for _, row in failed.iterrows():

        with st.expander(
            f"{row['id']} — {row['category']}"
        ):

            st.markdown("**Question**")
            st.write(row["question"])

            st.markdown("**AI Response**")
            st.write(row["answer"])


st.subheader("Retrieval Optimization")

comparison_path = (
    REPORT_DIR / "retrieval_comparison.csv"
)

if comparison_path.exists():

    comparison = pd.read_csv(
        comparison_path
    ).sort_values("top_k")

    st.line_chart(
        comparison.set_index("top_k")[
            [
                "mean_precision",
                "mean_recall",
                "f1"
            ]
        ]
    )

    st.dataframe(
        comparison,
        hide_index=True
    )

else:

    st.info(
        "Run compare_retrieval.py to generate "
        "retrieval experiment results."
    )


st.subheader("All Evaluation Results")

st.dataframe(
    results,
    hide_index=True
)

st.download_button(
    label="Download Evaluation Report",
    data=results_path.read_bytes(),
    file_name="opspilot_evaluation.csv",
    mime="text/csv"
)
