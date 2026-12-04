import pandas as pd
import numpy as np
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

algorithms = {
    "Apriori": "apriori",
    "FP-Growth": "fp_growth",
    "Spark FP-Growth": "spark"
}

itemsets = {}
rules = {}

def normalize(value):
    return tuple(sorted(json.loads(value)))

for name, prefix in algorithms.items():

    items = pd.read_csv(
        RESULTS_DIR / f"{prefix}_itemsets.csv"
    )

    r = pd.read_csv(
        RESULTS_DIR / f"{prefix}_rules.csv"
    )

    items["key"] = items["itemsets"].apply(normalize)

    r["antecedent_key"] = r["antecedents"].apply(normalize)
    r["consequent_key"] = r["consequents"].apply(normalize)

    itemsets[name] = items
    rules[name] = r

print("\n=== ITEMSET VALIDATION ===")

base = itemsets["Apriori"].set_index("key")["support"]

for name in ["FP-Growth", "Spark FP-Growth"]:

    other = itemsets[name].set_index("key")["support"]

    same_keys = set(base.index) == set(other.index)

    same_support = same_keys and np.allclose(
        base.sort_index().values,
        other.sort_index().values
    )

    print(f"\nApriori vs {name}")
    print("Same itemsets:", same_keys)
    print("Same support:", same_support)

print("\n=== RULE VALIDATION ===")

def prepare_rules(df, single_consequent=False):

    df = df.copy()

    if single_consequent:
        df = df[
            df["consequent_key"].apply(len) == 1
        ]

    return df.set_index(
        ["antecedent_key", "consequent_key"]
    )[["support", "confidence", "lift"]].sort_index()

validation = []

for name in ["FP-Growth", "Spark FP-Growth"]:

    single = name == "Spark FP-Growth"

    a = prepare_rules(rules["Apriori"], single)
    b = prepare_rules(rules[name], single)

    same_rules = a.index.equals(b.index)

    same_metrics = same_rules and np.allclose(
        a.values,
        b.values
    )

    print(f"\nApriori vs {name}")
    print("Comparable Apriori rules:", len(a))
    print("Comparable rules:", len(b))
    print("Same rules:", same_rules)
    print("Same metrics:", same_metrics)

    validation.append({
        "comparison": f"Apriori vs {name}",
        "apriori_rules": len(a),
        "compared_rules": len(b),
        "same_rules": same_rules,
        "same_metrics": same_metrics
    })

pd.DataFrame(validation).to_csv(
    RESULTS_DIR / "validation_report.csv",
    index=False
)

print("\nValidation completed!")
