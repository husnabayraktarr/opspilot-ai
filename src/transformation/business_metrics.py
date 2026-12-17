
import duckdb

with duckdb.connect(
    "data/opspilot.duckdb",
    read_only=True
) as conn:

    metrics = conn.execute("""
        SELECT
            COUNT(DISTINCT order_id) AS total_orders,
            SUM(quantity) AS units_sold,
            ROUND(SUM(price), 2) AS total_sales,
            ROUND(SUM(freight_value), 2) AS shipping_cost,
            ROUND(
                SUM(price) / COUNT(DISTINCT order_id),
                2
            ) AS average_order_value
        FROM fact_sales
    """).fetchdf()

    print("\nBUSINESS METRICS")
    print(metrics.to_string(index=False))

    categories = conn.execute("""
        SELECT
            category,
            SUM(quantity) AS units_sold,
            ROUND(SUM(price), 2) AS total_sales
        FROM fact_sales
        GROUP BY category
        ORDER BY total_sales DESC
        LIMIT 10
    """).fetchdf()

    print("\nTOP 10 PRODUCT CATEGORIES")
    print(categories.to_string(index=False))
