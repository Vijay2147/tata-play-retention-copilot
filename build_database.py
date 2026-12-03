import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"

DATA_FILES = {
    "subscribers": BASE_DIR / "data" / "clean" / "subscribers.csv",
    "recharges": BASE_DIR / "data" / "clean" / "recharges.csv",
    "plans": BASE_DIR / "data" / "clean" / "plans.csv",
    "tickets": BASE_DIR / "data" / "raw" / "tickets.csv",
}

print("DATABASE UPDATE STARTED")

conn = sqlite3.connect(DB_PATH)

for table_name, file_path in DATA_FILES.items():
    if not file_path.exists():
        raise FileNotFoundError(f"Missing data file: {file_path}")

    df = pd.read_csv(file_path)

    df.to_sql(
        table_name,
        conn,
        if_exists="replace",
        index=False
    )

    print(f"{table_name}: {len(df)} rows loaded")
    print(f"Columns: {list(df.columns)}")

print("\nDATABASE TABLES:")

tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;",
    conn
)

print(tables.to_string(index=False))

conn.close()

print("\nDATABASE UPDATED SUCCESSFULLY")