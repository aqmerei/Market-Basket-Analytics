import pandas as pd
import time
import gc
from pathlib import Path
from mlxtend.frequent_patterns import (
    apriori,
    fpgrowth,
    association_rules
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

SUPPORT_VALUES = [0.05, 0.03, 0.02, 0.01]
MIN_CONFIDENCE = 0.30
MAX_LEN = 3
REPEATS = 3

print("Loading basket matrix...")

basket = pd.read_pickle(
    DATA_DIR / "basket_matrix.pkl"
)

basket = basket.astype(
    pd.SparseDtype(bool, False)
)

algorithms = {
    "Apriori": apriori,
    "FP-Growth": fpgrowth
}

results = []

print("\n=== BENCHMARK EXPERIMENT ===")
print("Transactions:", len(basket))
print("Products:", len(basket.columns))
print("Repeats:", REPEATS)

for support in SUPPORT_VALUES:

    for repeat in range(1, REPEATS + 1):

        order = list(algorithms.items())

        if repeat % 2 == 0:
            order.reverse()

        for name, algorithm in order:

            gc.collect()

            print(
                f"\n{name} | "
                f"Support={support:.0%} | "
                f"Run {repeat}/{REPEATS}",
                flush=True
            )

            params = {
                "min_support": support,
                "use_colnames": True,
                "max_len": MAX_LEN
            }

            if name == "Apriori":
                params["low_memory"] = True

            start = time.perf_counter()

            itemsets = algorithm(basket, **params)

            mining_time = time.perf_counter() - start

            start_rules = time.perf_counter()

            if itemsets.empty or not any(
                itemsets["itemsets"].apply(len) > 1
            ):
                rules = pd.DataFrame(
                    columns=["lift"]
                )
            else:
                rules = association_rules(
                    itemsets,
                    metric="confidence",
                    min_threshold=MIN_CONFIDENCE,
                    num_itemsets=len(basket)
                )

            rules_time = time.perf_counter() - start_rules

            result = {
                "algorithm": name,
                "min_support": support,
                "min_confidence": MIN_CONFIDENCE,
                "repeat": repeat,
                "itemsets": len(itemsets),
                "rules": len(rules),
                "positive_rules": int(
                    (rules["lift"] > 1).sum()
                ),
                "mining_time_sec": mining_time,
                "rules_time_sec": rules_time,
                "total_time_sec": mining_time + rules_time
            }

            results.append(result)

            print("Itemsets:", len(itemsets))
            print("Rules:", len(rules))
            print(
                f"Time: {mining_time + rules_time:.4f} sec"
            )

            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "benchmark_raw.csv",
                index=False
            )

            del itemsets, rules

raw = pd.DataFrame(results)

summary = (
    raw.groupby(
        ["algorithm", "min_support"],
        as_index=False
    )
    .agg(
        itemsets=("itemsets", "first"),
        rules=("rules", "first"),
        positive_rules=("positive_rules", "first"),
        median_time_sec=("total_time_sec", "median"),
        mean_time_sec=("total_time_sec", "mean"),
        min_time_sec=("total_time_sec", "min"),
        max_time_sec=("total_time_sec", "max"),
        std_time_sec=("total_time_sec", "std")
    )
)

summary.to_csv(
    RESULTS_DIR / "benchmark_summary.csv",
    index=False
)

print("\n=== FINAL BENCHMARK RESULTS ===")
print(summary.round(4).to_string(index=False))

print("\nBenchmark completed successfully!")
