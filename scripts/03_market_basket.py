import pandas as pd
from pathlib import Path
from mlxtend.preprocessing import TransactionEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

print("Loading cleaned dataset...")

df = pd.read_parquet(
    DATA_DIR / "online_retail_clean.parquet"
)

# Create product dictionary
product_names = (
    df.groupby("StockCode")["Description"]
    .agg(lambda x: x.value_counts().index[0])
    .reset_index()
)

product_names.to_csv(
    RESULTS_DIR / "product_dictionary.csv",
    index=False
)

# Group products by invoice
baskets = (
    df.groupby("InvoiceNo")["StockCode"]
    .apply(lambda x: sorted(set(x)))
    .reset_index(name="items")
)

baskets["basket_size"] = baskets["items"].apply(len)

print("\n=== BASKET STATISTICS ===")
print("Total baskets:", len(baskets))
print("Unique products:", df["StockCode"].nunique())
print("Average basket size:", round(baskets["basket_size"].mean(), 2))
print("Median basket size:", baskets["basket_size"].median())
print("Minimum basket size:", baskets["basket_size"].min())
print("Maximum basket size:", baskets["basket_size"].max())
print("Single-product baskets:", (baskets["basket_size"] == 1).sum())

print("\n=== FIRST 5 BASKETS ===")
print(baskets.head().to_string(index=False))

# Save transaction baskets for Spark
baskets.to_parquet(
    DATA_DIR / "transactions.parquet",
    index=False
)

# One-hot encoding
print("\nCreating sparse one-hot matrix...")

transactions = baskets["items"].tolist()

encoder = TransactionEncoder()

encoded = encoder.fit(transactions).transform(
    transactions,
    sparse=True
)

basket_matrix = pd.DataFrame.sparse.from_spmatrix(
    encoded,
    columns=encoder.columns_
)

print("\n=== BASKET MATRIX ===")
print("Shape:", basket_matrix.shape)
print(basket_matrix.iloc[:5, :10])

memory = basket_matrix.memory_usage(deep=True).sum() / 1024**2

print(f"\nSparse matrix memory: {memory:.2f} MB")

# Save sparse matrix for Apriori and FP-Growth
basket_matrix.to_pickle(
    DATA_DIR / "basket_matrix.pkl"
)

# Product frequency
frequency = (
    df[["InvoiceNo", "StockCode"]]
    .drop_duplicates()
    .groupby("StockCode")
    .size()
    .reset_index(name="transaction_count")
)

frequency["support"] = (
    frequency["transaction_count"] / len(baskets)
)

frequency = frequency.merge(
    product_names,
    on="StockCode",
    how="left"
)

frequency = frequency.sort_values(
    "transaction_count",
    ascending=False
)

frequency.to_csv(
    RESULTS_DIR / "product_frequency.csv",
    index=False
)

print("\n=== TOP 10 FREQUENT PRODUCTS ===")
print(frequency.head(10).to_string(index=False))

print("\nMarket basket preparation completed!")
