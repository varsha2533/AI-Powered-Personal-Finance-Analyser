import pandas as pd

# ====== LOAD ======
CSV_PATH = "ml_final2/dataset_v7_basic.csv"   # adjust if needed
df = pd.read_csv(CSV_PATH)

print("Loaded:", len(df), "rows")

# Handle NaN categories
df['category'] = df['category'].fillna("Unknown")

# ====== GROUP BY CATEGORY ======
grouped = df.groupby("category")["amount"]

stats_df = pd.DataFrame({
    "count": grouped.count(),
    "mean": grouped.mean(),
    "std": grouped.std(),
    "min": grouped.min(),
    "max": grouped.max(),
    "p50": grouped.quantile(0.50),
    "p75": grouped.quantile(0.75),
    "p90": grouped.quantile(0.90),
    "p95": grouped.quantile(0.95),
    "p99": grouped.quantile(0.99),
})

# Round for readability
stats_df = stats_df.round(2)

print("\n===== CATEGORY STATS =====\n")
print(stats_df)

# Save to file for rule engine
stats_df.to_csv("ml_final2/category_stats.csv")
print("\nSaved → ml_final2/category_stats.csv")