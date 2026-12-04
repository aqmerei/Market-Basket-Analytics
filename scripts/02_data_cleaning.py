import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("Loading Parquet dataset...")

df = pd.read_parquet(DATA_DIR / "online_retail_raw.parquet")

initial_rows = len(df)
report = []

def clean_step(name, mask):
    global df
    before = len(df)
    df = df.loc[mask].copy()
    removed = before - len(df)

    report.append({
        "operation": name,
        "before": before,
        "removed": removed,
        "after": len(df)
    })

    print(f"{name}: removed {removed}, remaining {len(df)}")


print("\n=== INITIAL DATA ===")
print("Rows:", initial_rows)

# 1. Remove duplicates
clean_step(
    "Remove duplicates",
    ~df.duplicated()
)

# 2. Normalize text columns
df["InvoiceNo"] = df["InvoiceNo"].astype("string").str.strip()
df["StockCode"] = df["StockCode"].astype("string").str.strip().str.upper()
df["Description"] = df["Description"].astype("string").str.strip().str.upper()

# 3. Remove cancelled transactions
clean_step(
    "Remove cancelled transactions",
    ~df["InvoiceNo"].str.upper().str.startswith("C", na=False)
)

# 4. Remove invalid quantities
clean_step(
    "Remove invalid quantities",
    df["Quantity"] > 0
)

# 5. Remove invalid prices
clean_step(
    "Remove invalid prices",
    df["UnitPrice"] > 0
)

# 6. Remove missing product descriptions
clean_step(
    "Remove missing descriptions",
    df["Description"].notna() &
    df["Description"].ne("")
)

# 7. Remove known non-product entries
service_codes = [
    "POST", "DOT", "M", "D", "BANK CHARGES",
    "AMAZONFEE", "CRUK", "C2", "S",
    "B", "PADS", "ADJUST", "ADJUST2"
]

clean_step(
    "Remove service entries",
    ~df["StockCode"].isin(service_codes)
)

# 8. Calculate transaction line value
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# 9. Extract date features
df["Year"] = df["InvoiceDate"].dt.year
df["Month"] = df["InvoiceDate"].dt.month
df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
df["Hour"] = df["InvoiceDate"].dt.hour

# 10. Save cleaned dataset
df.to_parquet(
    DATA_DIR / "online_retail_clean.parquet",
    index=False,
    compression="snappy",
    coerce_timestamps="us"
)

# 11. Save cleaning report
report_df = pd.DataFrame(report)

report_df.to_csv(
    RESULTS_DIR / "cleaning_report.csv",
    index=False
)

print("\n=== CLEANING REPORT ===")
print(report_df.to_string(index=False))

print("\n=== FINAL DATASET ===")
print("Initial rows:", initial_rows)
print("Cleaned rows:", len(df))
print("Removed rows:", initial_rows - len(df))
print("Columns:", len(df.columns))
print("Transactions:", df["InvoiceNo"].nunique())
print("Products:", df["StockCode"].nunique())
print("Countries:", df["Country"].nunique())
print("Known customers:", df["CustomerID"].nunique())
print("Missing CustomerID:", df["CustomerID"].isna().sum())

print("\n=== DATA RETENTION ===")
print(f"Retained: {len(df) / initial_rows * 100:.2f}%")
print(f"Removed: {(initial_rows - len(df)) / initial_rows * 100:.2f}%")

print("\n=== SALES INFORMATION ===")
print(f"Gross positive sales: GBP {df['TotalPrice'].sum():,.2f}")
print("Total units:", df["Quantity"].sum())

print("\nCleaning completed successfully!")
