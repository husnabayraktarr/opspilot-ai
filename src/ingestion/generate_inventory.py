
import pandas as pd
import duckdb

inventory = pd.DataFrame([
    {
        "category": "health_beauty",
        "warehouse_id": "WH001",
        "current_stock": 350,
        "supplier_lead_time_days": 14,
        "safety_stock": 100,
        "unit_cost": 35.0,
        "as_of_date": "2018-07-31",
        "data_source": "synthetic"
    }
])

inventory.to_csv(
    "data/raw/inventory_snapshot.csv",
    index=False
)

with duckdb.connect("data/opspilot.duckdb") as conn:

    conn.execute("""
        CREATE OR REPLACE TABLE inventory_snapshot AS
        SELECT * FROM inventory
    """)

print("Inventory snapshot created.")
print(inventory.to_string(index=False))
