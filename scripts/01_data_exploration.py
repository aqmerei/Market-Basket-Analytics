import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "Online Retail.xlsx"

print("Loading dataset...")

df = pd.read_excel(FILE_PATH)

print("\n=== DATASET INFORMATION ===")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n=== FIRST 5 ROWS ===")
print(df.head().to_string())

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DUPLICATES ===")
print(df.duplicated().sum())

print("\n=== UNIQUE VALUES ===")
print("Transactions:", df["InvoiceNo"].nunique())
print("Products:", df["StockCode"].nunique())
print("Customers:", df["CustomerID"].nunique())
print("Countries:", df["Country"].nunique())

print("\n=== DATE RANGE ===")
print("Start:", df["InvoiceDate"].min())
print("End:", df["InvoiceDate"].max())

print("\n=== TOP 10 COUNTRIES ===")
print(df["Country"].value_counts().head(10))

print("\n=== DATA QUALITY ===")
print("Negative quantities:", (df["Quantity"] < 0).sum())
print("Invalid prices:", (df["UnitPrice"] <= 0).sum())

print("\n=== TOP 10 PRODUCTS BY RECORD COUNT ===")
print(df["Description"].value_counts().head(10))

print("\n=== DATASET MEMORY ===")
memory = df.memory_usage(deep=True).sum() / 1024**2
print(f"Memory usage: {memory:.2f} MB")

# Convert mixed data types
df["InvoiceNo"] = df["InvoiceNo"].astype("string")
df["StockCode"] = df["StockCode"].astype("string")
df["Description"] = df["Description"].astype("string")
df["Country"] = df["Country"].astype("string")
df["CustomerID"] = df["CustomerID"].astype("Int64")

# Save dataset in Parquet format
df.to_parquet(
    BASE_DIR / "data" / "online_retail_raw.parquet",
    engine="pyarrow",
    index=False,
    compression="snappy",
    coerce_timestamps="us"
)

print("\nParquet file saved successfully!")
print("Analysis completed!")

print("\nParquet file saved successfully!")
print("Analysis completed!")
