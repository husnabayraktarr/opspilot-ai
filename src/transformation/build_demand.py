
import duckdb

with duckdb.connect("data/opspilot.duckdb") as conn:

    conn.execute("""
        CREATE OR REPLACE TABLE daily_demand AS

        SELECT
            order_date,
            category,
            SUM(quantity) AS demand,
            ROUND(SUM(price), 2) AS sales

        FROM fact_sales

        GROUP BY
            order_date,
            category

        ORDER BY
            order_date,
            category
    """)

    df = conn.execute("""
        SELECT *
        FROM daily_demand
        ORDER BY order_date, category
    """).fetchdf()

    df.to_csv(
        "data/processed/daily_demand.csv",
        index=False
    )

    print("Demand dataset created.")
    print("Dataset shape:", df.shape)
    print(df.head(10).to_string(index=False))

    print("\nDate range:")
    print(df["order_date"].min())
    print(df["order_date"].max())
