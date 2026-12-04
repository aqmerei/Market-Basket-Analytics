import pandas as pd
import time
import psutil
import os
import json
from pathlib import Path
from mlxtend.frequent_patterns import apriori, association_rules

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# Algorithm parameters
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.30
MAX_LEN = 3

print("Loading basket matrix...")

basket = pd.read_pickle(
    DATA_DIR / "basket_matrix.pkl"
)

basket = basket.astype(pd.SparseDtype(bool, False))

products = pd.read_csv(
    RESULTS_DIR / "product_dictionary.csv",
    dtype={"StockCode": str}
)

product_map = dict(
    zip(products["StockCode"], products["Description"])
)

def get_names(items):
    return " + ".join(
        product_map.get(str(item), str(item))
        for item in sorted(items)
    )

print("\n=== APRIORI PARAMETERS ===")
print("Transactions:", len(basket))
print("Products:", len(basket.columns))
print("Min support:", MIN_SUPPORT)
print("Min confidence:", MIN_CONFIDENCE)
print("Max itemset length:", MAX_LEN)

process = psutil.Process(os.getpid())

memory_before = process.memory_info().rss / 1024**2

print("\nRunning Apriori...")

start_time = time.perf_counter()

frequent_itemsets = apriori(
    basket,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LEN,
    low_memory=True
)

apriori_time = time.perf_counter() - start_time

print("Frequent itemsets:", len(frequent_itemsets))
print(f"Apriori time: {apriori_time:.4f} seconds")

# Generate association rules
print("\nGenerating association rules...")

rules_start = time.perf_counter()

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=MIN_CONFIDENCE,
    num_itemsets=len(basket)
)

rules_time = time.perf_counter() - rules_start

memory_after = process.memory_info().rss / 1024**2

rules["antecedent_names"] = rules["antecedents"].apply(get_names)
rules["consequent_names"] = rules["consequents"].apply(get_names)

rules["transaction_count"] = (
    rules["support"] * len(basket)
).round().astype(int)

rules = rules.sort_values(
    ["lift", "confidence"],
    ascending=False
)

positive_rules = rules[rules["lift"] > 1].copy()

print("\n=== APRIORI RESULTS ===")
print("Frequent itemsets:", len(frequent_itemsets))
print("Association rules:", len(rules))
print("Positive association rules:", len(positive_rules))

print("\n=== TOP 15 RULES BY LIFT ===")

columns = [
    "antecedent_names",
    "consequent_names",
    "support",
    "confidence",
    "lift",
    "transaction_count"
]

print(
    positive_rules[columns]
    .head(15)
    .round(4)
    .to_string(index=False)
)

# Save frequent itemsets
frequent_itemsets["product_names"] = (
    frequent_itemsets["itemsets"].apply(get_names)
)

frequent_itemsets["length"] = (
    frequent_itemsets["itemsets"].apply(len)
)

frequent_itemsets["itemsets"] = (
    frequent_itemsets["itemsets"]
    .apply(lambda x: json.dumps(sorted(x)))
)

frequent_itemsets.to_csv(
    RESULTS_DIR / "apriori_itemsets.csv",
    index=False
)

# Save association rules
for col in ["antecedents", "consequents"]:
    rules[col] = rules[col].apply(
        lambda x: json.dumps(sorted(x))
    )

rules.to_csv(
    RESULTS_DIR / "apriori_rules.csv",
    index=False
)

# Save performance metrics
metrics = {
    "algorithm": "Apriori",
    "transactions": len(basket),
    "products": len(basket.columns),
    "min_support": MIN_SUPPORT,
    "min_confidence": MIN_CONFIDENCE,
    "max_len": MAX_LEN,
    "frequent_itemsets": len(frequent_itemsets),
    "rules": len(rules),
    "positive_rules": len(positive_rules),
    "execution_time_sec": apriori_time,
    "rules_time_sec": rules_time,
    "total_time_sec": apriori_time + rules_time,
    "memory_before_mb": memory_before,
    "memory_after_mb": memory_after,
    "memory_difference_mb": memory_after - memory_before
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "apriori_metrics.csv",
    index=False
)

print("\n=== PERFORMANCE ===")
print(f"Apriori time: {apriori_time:.4f} sec")
print(f"Rules generation time: {rules_time:.4f} sec")
print(f"Total time: {apriori_time + rules_time:.4f} sec")
print(f"Memory before: {memory_before:.2f} MB")
print(f"Memory after: {memory_after:.2f} MB")
print(f"Memory difference: {memory_after - memory_before:.2f} MB")

print("\nApriori completed successfully!")
