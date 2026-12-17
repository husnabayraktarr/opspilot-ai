

from pathlib import Path
import pandas as pd
import duckdb

RAW_DIR = Path("data/raw")
DB_PATH = "data/opspilot.duckdb"


def ingest_data():

    csv_files = sorted(RAW_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV files found")

    with duckdb.connect(DB_PATH) as conn:

        for file in csv_files:

            table_name = (
                file.stem
                .removeprefix("olist_")
                .removesuffix("_dataset")
            )

            df = pd.read_csv(file)

            conn.execute(f'''
                CREATE OR REPLACE TABLE "{table_name}" AS
                SELECT * FROM df
            ''')

            print(f"{table_name}: {len(df):,} rows loaded")

        print("\nAvailable tables:")
        print(conn.execute("SHOW TABLES").fetchdf())


if __name__ == "__main__":
    ingest_data()
