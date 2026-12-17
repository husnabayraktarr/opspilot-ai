
from src.ai.forecast_lineage import (
    get_forecast_lineage
)


import duckdb
import pandas as pd
import json

DB_PATH = "data/opspilot.duckdb"


def query_database(query):

    with duckdb.connect(
        DB_PATH,
        read_only=True
    ) as conn:

        df = conn.execute(query).fetchdf()

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso"
        )
    )


def get_sales_metrics():

    return query_database("""
        SELECT
            COUNT(DISTINCT order_id) AS total_orders,
            SUM(quantity) AS units_sold,
            ROUND(SUM(price), 2) AS merchandise_sales_brl
        FROM fact_sales
    """)


def get_top_categories():

    return query_database("""
        SELECT
            category,
            SUM(quantity) AS units_sold,
            ROUND(SUM(price), 2) AS sales_brl
        FROM fact_sales
        GROUP BY category
        ORDER BY sales_brl DESC
        LIMIT 5
    """)


def get_demand_forecast():

    lineage = get_forecast_lineage()

    df = pd.read_csv(
        "data/processed/future_forecast.csv"
    )

    return {
        "category": str(
            df["category"].iloc[0]
        ),
        "forecast_start": str(
            df["order_date"].min()
        ),
        "forecast_end": str(
            df["order_date"].max()
        ),
        "forecast_days": len(df),
        "total_predicted_demand": round(
            float(df["predicted_demand"].sum()),
            2
        ),
        "average_daily_demand": round(
            float(df["predicted_demand"].mean()),
            2
        ),
        "model": lineage["model_name"],
        "model_version": lineage["model_version"],
        "model_uri": lineage["model_uri"],
        "run_id": lineage["run_id"],
        "published_at": lineage["published_at"],
        "lineage_verified": lineage[
            "lineage_verified"
        ],
        "demand_definition": (
            "Historical delivered sales proxy"
        )
    }


def get_inventory_risk():

    return query_database("""
        SELECT *
        FROM inventory_risk
    """)


TOOLS = {
    "get_sales_metrics": get_sales_metrics,
    "get_top_categories": get_top_categories,
    "get_demand_forecast": get_demand_forecast,
    "get_inventory_risk": get_inventory_risk
}


if __name__ == "__main__":

    for name, function in TOOLS.items():

        print(f"\n{name}")

        print(json.dumps(
            function(),
            indent=2
        ))