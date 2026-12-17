
import duckdb

DB_PATH = "data/opspilot.duckdb"


def build_sales():

    with duckdb.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE OR REPLACE TABLE fact_sales AS

            SELECT
                o.order_id,
                i.order_item_id,
                CAST(o.order_purchase_timestamp AS DATE)
                    AS order_date,
                o.customer_id,
                i.product_id,
                i.seller_id,

                COALESCE(
                    t.product_category_name_english,
                    p.product_category_name,
                    'unknown'
                ) AS category,

                i.price,
                i.freight_value,

                i.price + i.freight_value
                    AS total_amount,

                1 AS quantity

            FROM orders AS o

            INNER JOIN order_items AS i
                ON o.order_id = i.order_id

            LEFT JOIN products AS p
                ON i.product_id = p.product_id

            LEFT JOIN product_category_name_translation AS t
                ON p.product_category_name =
                   t.product_category_name

            WHERE o.order_status = 'delivered'
        """)

        print("Sales fact table created.")

        print(conn.execute("""
            SELECT *
            FROM fact_sales
            LIMIT 5
        """).fetchdf().to_string(index=False))

        print(conn.execute("""
            SELECT COUNT(*) AS total_rows
            FROM fact_sales
        """).fetchdf())


if __name__ == "__main__":
    build_sales()
