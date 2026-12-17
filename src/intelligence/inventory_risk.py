
import pandas as pd
import duckdb
import math

DB_PATH = "data/opspilot.duckdb"

forecast = pd.read_csv(
    "data/processed/future_forecast.csv",
    parse_dates=["order_date"]
)

forecast = forecast[
    forecast["category"] == "health_beauty"
].sort_values("order_date").copy()

with duckdb.connect(DB_PATH) as conn:

    inventory = conn.execute("""
        SELECT *
        FROM inventory_snapshot
        WHERE category = 'health_beauty'
    """).fetchdf()

    if len(inventory) != 1:
        raise ValueError("Expected one inventory snapshot")

    if len(forecast) != 30:
        raise ValueError("Expected a 30-day forecast")

    stock = inventory.iloc[0]

    current_stock = int(stock["current_stock"])
    lead_time = int(stock["supplier_lead_time_days"])
    safety_stock = int(stock["safety_stock"])
    unit_cost = float(stock["unit_cost"])

    demand = forecast["predicted_demand"]

    if demand.isna().any() or (demand < 0).any():
        raise ValueError("Invalid demand predictions")

    if not 1 <= lead_time <= len(forecast):
        raise ValueError("Lead time outside forecast horizon")

    expected_dates = pd.date_range(
        pd.Timestamp(stock["as_of_date"])
        + pd.Timedelta(days=1),
        periods=30
    )

    if not forecast["order_date"].reset_index(
        drop=True
    ).equals(pd.Series(expected_dates)):
        raise ValueError("Forecast dates do not match snapshot")

    # Forecast metrics
    total_demand = demand.sum()
    average_demand = demand.mean()

    lead_time_demand = demand.head(
        lead_time
    ).sum()

    reorder_point = math.ceil(
        lead_time_demand + safety_stock
    )

    # Daily inventory projection
    forecast["cumulative_demand"] = demand.cumsum()

    forecast["projected_inventory"] = (
        current_stock
        - forecast["cumulative_demand"]
    ).clip(lower=0)

    forecast["cumulative_unmet_demand"] = (
        forecast["cumulative_demand"]
        - current_stock
    ).clip(lower=0)

    # Find first day of inventory depletion
    stockout = forecast[
        forecast["projected_inventory"] <= 0
    ]

    stockout_date = (
        stockout.iloc[0]["order_date"]
        if not stockout.empty
        else pd.NaT
    )

    # Determine risk level
    if current_stock <= lead_time_demand:
        risk_level = "CRITICAL"

        action = (
            "Expedite replenishment or transfer stock "
            "from another warehouse."
        )

    elif current_stock <= reorder_point:
        risk_level = "HIGH"

        action = (
            "Place a replenishment order immediately."
        )

    elif current_stock < total_demand:
        risk_level = "MEDIUM"

        action = (
            "Schedule replenishment within "
            "the forecast horizon."
        )

    else:
        risk_level = "LOW"

        action = "Continue monitoring inventory."

    recommended_order = max(
        0,
        math.ceil(
            total_demand
            + safety_stock
            - current_stock
        )
    )

    summary = pd.DataFrame([{
        "category": stock["category"],
        "warehouse_id": stock["warehouse_id"],
        "as_of_date": stock["as_of_date"],
        "current_stock": current_stock,
        "forecast_30d": round(total_demand, 2),
        "average_daily_demand": round(
            average_demand, 2
        ),
        "lead_time_days": lead_time,
        "lead_time_demand": round(
            lead_time_demand, 2
        ),
        "reorder_point": reorder_point,
        "stockout_date": stockout_date,
        "risk_level": risk_level,
        "recommended_order": recommended_order,
        "estimated_order_cost": round(
            recommended_order * unit_cost, 2
        ),
        "recommended_action": action,
        "inventory_source": "synthetic"
    }])

    conn.execute("""
        CREATE OR REPLACE TABLE inventory_risk AS
        SELECT * FROM summary
    """)

    conn.execute("""
        CREATE OR REPLACE TABLE inventory_projection AS
        SELECT * FROM forecast
    """)

summary.to_csv(
    "data/processed/inventory_risk.csv",
    index=False
)

forecast.to_csv(
    "data/processed/inventory_projection.csv",
    index=False
)

print("\nINVENTORY RISK ANALYSIS")
print(summary.T.to_string(header=False))

print("\nInventory analysis completed.")
