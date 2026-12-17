
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

from src.ai.tools import (
    get_sales_metrics,
    get_top_categories,
    get_inventory_risk
)

from src.ai.local_agent import ask_agent


st.set_page_config(
    page_title="OpsPilot AI",
    page_icon="📦",
    layout="wide"
)

st.title("OpsPilot AI")
st.caption(
    "Intelligent Supply Chain & Business Analytics Platform"
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a module",
    [
        "Executive Dashboard",
        "Demand Forecasting",
        "Inventory Intelligence",
        "AI Assistant"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Data Engineering + Machine Learning + Generative AI"
)

st.sidebar.caption(
    "Historical Olist data and synthetic inventory."
)


# =====================================
# EXECUTIVE DASHBOARD
# =====================================

if page == "Executive Dashboard":

    st.header("Executive Dashboard")

    sales = get_sales_metrics()[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Orders",
        f"{sales['total_orders']:,}"
    )

    col2.metric(
        "Units Sold",
        f"{sales['units_sold']:,.0f}"
    )

    col3.metric(
        "Merchandise Sales",
        f"R${sales['merchandise_sales_brl']:,.2f}"
    )

    st.subheader("Top Product Categories")

    categories = pd.DataFrame(
        get_top_categories()
    )

    st.bar_chart(
        categories.set_index("category")["sales_brl"]
    )

    st.dataframe(
        categories,
        hide_index=True,
        use_container_width=True
    )


# =====================================
# DEMAND FORECASTING
# =====================================

elif page == "Demand Forecasting":

    st.header("Demand Forecasting")

    forecast = pd.read_csv(
        ROOT / "data/processed/future_forecast.csv",
        parse_dates=["order_date"]
    )

    category = st.selectbox(
        "Product Category",
        sorted(forecast["category"].unique())
    )

    filtered = forecast[
        forecast["category"] == category
    ].sort_values("order_date")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Demand",
        f"{filtered['predicted_demand'].sum():,.2f}"
    )

    col2.metric(
        "Average Daily Demand",
        f"{filtered['predicted_demand'].mean():,.2f}"
    )

    col3.metric(
        "Forecast Days",
        len(filtered)
    )

    st.subheader("Future Demand Projection")

    st.line_chart(
        filtered.set_index("order_date")[
            "predicted_demand"
        ]
    )

    st.dataframe(
        filtered,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Model: Random Forest Regressor. "
        "Forecasts are estimates based on historical sales."
    )


# =====================================
# INVENTORY INTELLIGENCE
# =====================================

elif page == "Inventory Intelligence":

    st.header("Inventory Intelligence")

    risk = get_inventory_risk()[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Current Stock",
        risk["current_stock"]
    )

    col2.metric(
        "Reorder Point",
        risk["reorder_point"]
    )

    col3.metric(
        "Recommended Order",
        risk["recommended_order"]
    )

    col4.metric(
        "Estimated Cost",
        f"R${risk['estimated_order_cost']:,.2f}"
    )

    st.subheader("Inventory Risk Assessment")

    level = risk["risk_level"]

    if level == "CRITICAL":
        st.error(f"Risk Level: {level}")

    elif level == "HIGH":
        st.warning(f"Risk Level: {level}")

    elif level == "MEDIUM":
        st.warning(f"Risk Level: {level}")

    else:
        st.success(f"Risk Level: {level}")

    st.write(
        "Projected stockout:",
        risk["stockout_date"] or "None within forecast"
    )

    st.write(
        "Recommended action:",
        risk["recommended_action"]
    )

    projection = pd.read_csv(
        ROOT / "data/processed/inventory_projection.csv",
        parse_dates=["order_date"]
    )

    projection["reorder_point"] = risk["reorder_point"]

    st.subheader("Projected Inventory Levels")

    st.line_chart(
        projection.set_index("order_date")[
            ["projected_inventory", "reorder_point"]
        ]
    )

    st.caption(
        "Simulation based on synthetic inventory "
        "and historical demand forecasts."
    )


# =====================================
# AI ASSISTANT
# =====================================

elif page == "AI Assistant":

    st.header("OpsPilot AI Assistant")

    st.caption(
        "Powered by Qwen 2.5 and Ollama"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if st.sidebar.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about sales, demand or inventory..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Analyzing business data..."):

                try:
                    answer = ask_agent(question)

                except Exception as error:
                    print(type(error).__name__)
                    answer = (
                        "Unable to complete the analysis. "
                        "Check that Ollama is running "
                        "and the business data is available."
                    )

                st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
