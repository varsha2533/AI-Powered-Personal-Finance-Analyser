import pandas as pd
from pathlib import Path
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset_v7_basic.csv"

@lru_cache()
def load_category_stats():
    df = pd.read_csv(DATASET_PATH)

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["category"] = df["category"].astype(str).str.strip()

    stats = {}

    for cat, grp in df.groupby("category"):
        if len(grp) < 30:
            continue  # unreliable category

        mean = float(grp["amount"].mean())
        std = float(grp["amount"].std())
        p95 = float(grp["amount"].quantile(0.95))
        p99 = float(grp["amount"].quantile(0.99))

        stats[cat] = {
            "mean": round(mean, 2),
            "std": round(std, 2),
            "p95": round(p95, 2),
            "p99": round(p99, 2),
            "count": int(len(grp)),
        }

    return stats