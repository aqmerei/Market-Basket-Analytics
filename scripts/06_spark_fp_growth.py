import os
import sys
import time
import json
import pandas as pd
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import size, col
from pyspark.ml.fpm import FPGrowth

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.30
MAX_LEN = 3

print("Starting Apache Spark...")

startup_start = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("MarketBasketAnalytics")
    .master("local[*]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.ui.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

startup_time = time.perf_counter() - startup_start

print("Spark version:", spark.version)
print("Spark master:", spark.sparkContext.master)
print("Spark UI:", spark.sparkContext.uiWebUrl)

print("\nLoading transactions...")

transactions = spark.read.parquet(
    (DATA_DIR / "transactions.parquet").as_uri()
)

transactions = transactions.select(
    "InvoiceNo", "items"
).cache()

transaction_count = transactions.count()

print("\n=== SPARK DATASET ===")
print("Transactions:", transaction_count)
print("Partitions:", transactions.rdd.getNumPartitions())

transactions.printSchema()
transactions.show(5, truncate=False)

print("\n=== SPARK FP-GROWTH PARAMETERS ===")
print("Min support:", MIN_SUPPORT)
print("Min confidence:", MIN_CONFIDENCE)

fp = FPGrowth(
    itemsCol="items",
    minSupport=MIN_SUPPORT,
    minConfidence=MIN_CONFIDENCE,
    numPartitions=8
)

print("\nTraining Spark FP-Growth...")

start_time = time.perf_counter()

model = fp.fit(transactions)

all_itemsets = model.freqItemsets.cache()
all_itemset_count = all_itemsets.count()

fit_time = time.perf_counter() - start_time

print("\nGenerating association rules...")

rules_start = time.perf_counter()

all_rules = model.associationRules.cache()
all_rule_count = all_rules.count()

rules_time = time.perf_counter() - rules_start

# Limit itemset length for comparison
itemsets = all_itemsets.filter(
    size(col("items")) <= MAX_LEN
)

rules = all_rules.filter(
    size(col("antecedent")) +
    size(col("consequent")) <= MAX_LEN
)

itemsets_pd = itemsets.toPandas()
rules_pd = rules.toPandas()

itemsets_pd["support"] = (
    itemsets_pd["freq"] / transaction_count
)

# Product dictionary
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

itemsets_pd["product_names"] = (
    itemsets_pd["items"].apply(get_names)
)

itemsets_pd["length"] = (
    itemsets_pd["items"].apply(len)
)

rules_pd["antecedent_names"] = (
    rules_pd["antecedent"].apply(get_names)
)

rules_pd["consequent_names"] = (
    rules_pd["consequent"].apply(get_names)
)

rules_pd["transaction_count"] = (
    rules_pd["support"] * transaction_count
).round().astype(int)

rules_pd = rules_pd.sort_values(
    ["lift", "confidence"],
    ascending=False
)

positive_rules = rules_pd[
    rules_pd["lift"] > 1
]

print("\n=== SPARK FP-GROWTH RESULTS ===")
print("All frequent itemsets:", all_itemset_count)
print("All association rules:", all_rule_count)
print("Itemsets with length <= 3:", len(itemsets_pd))
print("Rules with length <= 3:", len(rules_pd))
print("Positive rules:", len(positive_rules))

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

# Save itemsets
itemsets_pd["items"] = itemsets_pd["items"].apply(
    lambda x: json.dumps(sorted(x))
)

itemsets_pd = itemsets_pd.rename(
    columns={"items": "itemsets"}
)

itemsets_pd.to_csv(
    RESULTS_DIR / "spark_itemsets.csv",
    index=False
)

# Save rules
for column in ["antecedent", "consequent"]:
    rules_pd[column] = rules_pd[column].apply(
        lambda x: json.dumps(sorted(x))
    )

rules_pd = rules_pd.rename(
    columns={
        "antecedent": "antecedents",
        "consequent": "consequents"
    }
)

rules_pd.to_csv(
    RESULTS_DIR / "spark_rules.csv",
    index=False
)

metrics = {
    "algorithm": "Spark FP-Growth",
    "transactions": transaction_count,
    "min_support": MIN_SUPPORT,
    "min_confidence": MIN_CONFIDENCE,
    "max_len_filter": MAX_LEN,
    "all_itemsets": all_itemset_count,
    "all_rules": all_rule_count,
    "frequent_itemsets": len(itemsets_pd),
    "rules": len(rules_pd),
    "positive_rules": len(positive_rules),
    "startup_time_sec": startup_time,
    "execution_time_sec": fit_time,
    "rules_time_sec": rules_time,
    "total_time_sec": fit_time + rules_time
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "spark_metrics.csv",
    index=False
)

print("\n=== SPARK PERFORMANCE ===")
print(f"Startup time: {startup_time:.4f} sec")
print(f"Training time: {fit_time:.4f} sec")
print(f"Rules time: {rules_time:.4f} sec")
print(f"Total computation time: {fit_time + rules_time:.4f} sec")

print("\nSpark FP-Growth completed successfully!")

print("\nSpark UI:", spark.sparkContext.uiWebUrl)

input("\nPress Enter to stop Spark...")

spark.stop()
