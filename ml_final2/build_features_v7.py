import numpy as np
import pandas as pd
from datetime import timedelta
from pandas.api.types import is_datetime64_any_dtype

INPUT_PATH = "/Users/varshaaa25/Desktop/merged_transactions_v7_with_synthetic.csv"
OUTPUT_PATH = "/Users/varshaaa25/Desktop/dataset_v7_basic.csv"


def main():
    print(f"Loading merged v7 data from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)
    print("Raw shape:", df.shape)
    print("Columns:", list(df.columns))

    # ---- Ensure timestamp is datetime (timezone-aware OK) ----
    if not is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", utc=True)
    else:
        if getattr(df["timestamp"].dt, "tz", None) is not None:
            df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")

    # ---- Sort by user & time ----
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    # ---- Time-based features ----
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.weekday  # 0=Mon, 6=Sun
    df["day_of_month"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5, 23]).astype(int)

    # ---- User-level stats ----
    grp_user = df.groupby("user_id")["amount"]
    df["user_mean_amount"] = grp_user.transform("mean")
    df["user_std_amount"] = grp_user.transform("std").fillna(0.0)
    df["user_tx_count"] = grp_user.transform("count")

    df["user_amount_z"] = (df["amount"] - df["user_mean_amount"]) / (df["user_std_amount"] + 1e-6)

    # ---- Category-level stats ----
    grp_cat = df.groupby("category")["amount"]
    df["cat_mean_amount"] = grp_cat.transform("mean")
    df["cat_std_amount"] = grp_cat.transform("std").fillna(0.0)
    df["cat_amount_z"] = (df["amount"] - df["cat_mean_amount"]) / (df["cat_std_amount"] + 1e-6)

    # ---- Time since last tx per user ----
    df["time_since_last_tx"] = df.groupby("user_id")["timestamp"].diff().dt.total_seconds()
    gap_global_median = df["time_since_last_tx"].median()
    df["time_since_last_tx"] = df["time_since_last_tx"].fillna(gap_global_median)

    # ---- User median gap & gap-to-median ----
    df["user_median_gap"] = df.groupby("user_id")["time_since_last_tx"].transform("median")
    df["gap_to_user_median"] = df["time_since_last_tx"] - df["user_median_gap"]

    # ---- Rolling features per user (using past amounts) ----
    print("Building rolling features...")
    grp_amount = df.groupby("user_id")["amount"]

    shifted = grp_amount.shift(1)

    df["rolling_5_mean_amount"] = (
        shifted.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    df["rolling_5_tx_count"] = (
        shifted.rolling(5, min_periods=1).count().reset_index(level=0, drop=True)
    )

    df["rolling_20_mean_amount"] = (
        shifted.rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    df["rolling_20_tx_count"] = (
        shifted.rolling(20, min_periods=1).count().reset_index(level=0, drop=True)
    )

    # ---- Ratios & absolute z-scores ----
    df["amount_to_user_mean"] = df["amount"] / (df["user_mean_amount"] + 1e-6)
    df["amount_to_cat_mean"] = df["amount"] / (df["cat_mean_amount"] + 1e-6)
    df["abs_user_amount_z"] = df["user_amount_z"].abs()
    df["abs_cat_amount_z"] = df["cat_amount_z"].abs()

    # ---- Interaction features ----
    df["night_x_amount"] = df["is_night"] * df["amount"]
    df["weekend_x_amount"] = df["is_weekend"] * df["amount"]

    high_gap_flag = (df["time_since_last_tx"] > 2 * df["user_median_gap"]).astype(int)
    df["high_gap_x_amount"] = high_gap_flag * df["amount"]

    # ---- Log amount ----
    df["log_amount"] = np.log1p(df["amount"].clip(lower=1))

    # ---- Category one-hot (like v5) ----
    print("One-hot encoding category...")
    cat_dummies = pd.get_dummies(df["category"], prefix="cat")
    df = pd.concat([df, cat_dummies], axis=1)

    print("Final feature df shape:", df.shape)

    # Save
    print(f"Saving feature dataset to: {OUTPUT_PATH}")
    df.to_csv(OUTPUT_PATH, index=False)
    print("Done.")


if __name__ == "__main__":
    main()