import numpy as np
import pandas as pd
from datetime import timedelta
from pandas.api.types import is_datetime64_any_dtype

# ================== CONFIG ==================
# If you want it on Desktop:
INPUT_PATH = "/Users/varshaaa25/Desktop/merged_transactions_trimmed.csv"
OUTPUT_PATH = "/Users/varshaaa25/Desktop/merged_transactions_v7_with_synthetic.csv"

N_SYNTHETIC = 100_000        # total synthetic rows
ANOMALY_RATE = 0.05          # 5% anomalies among synthetic
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def main():
    print(f"Loading reference data from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)

    print("Original shape:", df.shape)
    print("Columns:", list(df.columns))

    # ---------- Ensure correct timestamp dtype ----------
    if not is_datetime64_any_dtype(df["timestamp"]):
        # Let pandas infer mixed ISO formats with timezone info
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", utc=True)
    else:
        # If it's already datetime with timezone, normalize to UTC
        if df["timestamp"].dt.tz is not None:
            df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")

    # ---------- Basic info ----------
    n_orig = df.shape[0]
    n_anom_orig = int(df["is_anomaly"].sum())
    print(f"Original anomalies: {n_anom_orig} / {n_orig} (~{n_anom_orig / n_orig:.2%})")

    # ---------- Distributions from real data ----------
    # Users
    user_counts = df["user_id"].value_counts()
    users = user_counts.index.values
    user_probs = (user_counts / user_counts.sum()).values

    # Categories
    cat_counts = df["category"].value_counts()
    categories = cat_counts.index.values
    cat_probs = (cat_counts / cat_counts.sum()).values

    # data_scope & timestamp_provided distribution
    scope_counts = df["data_scope"].value_counts(normalize=True)
    scope_values = scope_counts.index.values
    scope_probs = scope_counts.values

    ts_flag_counts = df["timestamp_provided"].value_counts(normalize=True)
    ts_flag_values = ts_flag_counts.index.values
    ts_flag_probs = ts_flag_counts.values

    # Amount distributions for normal vs anomaly
    normal_df = df[df["is_anomaly"] == 0].copy()
    anomaly_df = df[df["is_anomaly"] == 1].copy()

    # For normals: log-normal fit to normal amounts
    normal_amounts = normal_df["amount"].clip(lower=1)
    log_norm = np.log(normal_amounts.values)
    mu_norm = log_norm.mean()
    sigma_norm = log_norm.std()
    print(f"Normal amount log-mean={mu_norm:.4f}, log-std={sigma_norm:.4f}")

    # For anomalies: use upper tail of real anomalies
    anom_amounts = anomaly_df["amount"].clip(lower=1)
    if len(anom_amounts) > 0:
        anom_p95 = np.percentile(anom_amounts, 95)
        anom_max = anom_amounts.max()
    else:
        # fallback in case no anomalies (shouldn't happen)
        anom_p95 = np.percentile(normal_amounts, 99)
        anom_max = normal_amounts.max()

    print(f"Anomaly amount tail: p95={anom_p95:.2f}, max={anom_max:.2f}")

    # Timestamp range from real data
    t_min = df["timestamp"].min()
    t_max = df["timestamp"].max()
    total_seconds = (t_max - t_min).total_seconds()
    print(f"Timestamps range from {t_min} to {t_max} (span: {total_seconds/86400:.1f} days)")

    # ---------- Synthetic counts ----------
    n_anom_synth = int(N_SYNTHETIC * ANOMALY_RATE)
    n_norm_synth = N_SYNTHETIC - n_anom_synth
    print("\nSynthetic plan:")
    print(f"  Normals : {n_norm_synth}")
    print(f"  Anomalies: {n_anom_synth} (rate={ANOMALY_RATE:.2%})")

    # ---------- Helper functions ----------
    def sample_timestamps(n):
        # uniform sampling over the real time range
        rand_seconds = np.random.rand(n) * total_seconds
        return [t_min + timedelta(seconds=float(s)) for s in rand_seconds]

    def sample_normal_amounts(n):
        # sample from log-normal fitted to real normal amounts
        logs = np.random.normal(mu_norm, sigma_norm, size=n)
        amounts = np.exp(logs)
        # clip to a reasonable INR range
        amounts = np.clip(amounts, 50, 2_00_000)  # 50 to 2 lakh as typical
        # round to 2 decimals
        return np.round(amounts, 2)

    def sample_anomaly_amounts(n):
        # big spikes: uniform between anomaly 95th perc and 1.5 * max
        lower = max(anom_p95, 10_000)       # ensure pretty big
        upper = max(anom_max * 1.5, lower + 1_000)
        amounts = np.random.uniform(lower, upper, size=n)
        return np.round(amounts, 2)

    # ---------- Generate synthetic normals ----------
    print("\nGenerating synthetic NORMAL transactions...")
    synth_norm = pd.DataFrame()
    synth_norm["user_id"] = np.random.choice(users, size=n_norm_synth, p=user_probs)
    synth_norm["category"] = np.random.choice(categories, size=n_norm_synth, p=cat_probs)
    synth_norm["timestamp"] = sample_timestamps(n_norm_synth)
    synth_norm["amount"] = sample_normal_amounts(n_norm_synth)
    synth_norm["data_scope"] = np.random.choice(scope_values, size=n_norm_synth, p=scope_probs)
    synth_norm["timestamp_provided"] = np.random.choice(ts_flag_values, size=n_norm_synth, p=ts_flag_probs)
    synth_norm["is_anomaly"] = 0
    synth_norm["description"] = "Synthetic normal transaction"

    # ---------- Generate synthetic anomalies ----------
    print("Generating synthetic ANOMALOUS transactions...")
    # Mix anomaly patterns:
    #  - 60% high-amount spikes
    #  - 40% weird category/time transactions
    n_high_amount = int(n_anom_synth * 0.6)
    n_weird = n_anom_synth - n_high_amount

    # High-amount anomalies
    user_high = np.random.choice(users, size=n_high_amount, p=user_probs)
    cat_high = np.random.choice(categories, size=n_high_amount, p=cat_probs)
    ts_high = sample_timestamps(n_high_amount)
    amt_high = sample_anomaly_amounts(n_high_amount)

    df_high = pd.DataFrame({
        "user_id": user_high,
        "category": cat_high,
        "timestamp": ts_high,
        "amount": amt_high,
        "data_scope": np.random.choice(scope_values, size=n_high_amount, p=scope_probs),
        "timestamp_provided": np.random.choice(ts_flag_values, size=n_high_amount, p=ts_flag_probs),
        "is_anomaly": np.ones(n_high_amount, dtype=int),
        "description": "Synthetic anomaly: high amount spike"
    })

    # Weird category/time anomalies
    risky_cats = [c for c in categories if c in ["Shopping", "Travel", "Rent", "Entertainment"]]
    if risky_cats:
        # combine risky + others but give slightly higher weight to risky
        cat_weights = []
        for c in categories:
            base = cat_counts[c]
            if c in risky_cats:
                base *= 1.5
            cat_weights.append(base)
        cat_weights = np.array(cat_weights, dtype=float)
        cat_weights /= cat_weights.sum()
        cat_weird = np.random.choice(categories, size=n_weird, p=cat_weights)
    else:
        cat_weird = np.random.choice(categories, size=n_weird, p=cat_probs)

    user_weird = np.random.choice(users, size=n_weird, p=user_probs)

    # For weird time: force hours mostly at night/odd hours (0-5, 23)
    ts_weird_base = sample_timestamps(n_weird)
    ts_weird = []
    for t in ts_weird_base:
        hour = np.random.choice([0, 1, 2, 3, 4, 5, 23])
        t2 = t.replace(hour=int(hour),
                       minute=int(np.random.randint(0, 60)),
                       second=int(np.random.randint(0, 60)))
        ts_weird.append(t2)

    # Amounts for weird category/time: normal-ish but slightly higher
    amt_weird = sample_normal_amounts(n_weird) * np.random.uniform(1.2, 2.0, size=n_weird)
    amt_weird = np.clip(amt_weird, 100, 2_50_000)
    amt_weird = np.round(amt_weird, 2)

    df_weird = pd.DataFrame({
        "user_id": user_weird,
        "category": cat_weird,
        "timestamp": ts_weird,
        "amount": amt_weird,
        "data_scope": np.random.choice(scope_values, size=n_weird, p=scope_probs),
        "timestamp_provided": np.random.choice(ts_flag_values, size=n_weird, p=ts_flag_probs),
        "is_anomaly": np.ones(n_weird, dtype=int),
        "description": "Synthetic anomaly: unusual category/time"
    })

    synth_anom = pd.concat([df_high, df_weird], ignore_index=True)

    # ---------- Combine synthetic ----------
    synth_all = pd.concat([synth_norm, synth_anom], ignore_index=True)
    print("\nSynthetic dataset shape:", synth_all.shape)
    print(
        "Synthetic anomalies:",
        synth_all["is_anomaly"].sum(),
        f"({synth_all['is_anomaly'].mean():.2%})"
    )

    # ---------- Add synthetic IDs so columns match original ----------
    if "id" in df.columns and "id" not in synth_all.columns:
        # Start IDs after the max existing one (if numeric)
        if pd.api.types.is_numeric_dtype(df["id"]):
            max_id = df["id"].max()
            if pd.isna(max_id):
                max_id = 0
        else:
            max_id = 0
        synth_all.insert(
            0,
            "id",
            np.arange(max_id + 1, max_id + 1 + len(synth_all), dtype=np.int64)
        )

    # Ensure column order matches original
    synth_all = synth_all[df.columns]

    # ---------- Merge original + synthetic ----------
    combined = pd.concat([df, synth_all], ignore_index=True)
    combined = combined.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    total_n = combined.shape[0]
    total_anom = int(combined["is_anomaly"].sum())
    print("\nCombined dataset:")
    print("  Rows:", total_n)
    print("  Anomalies:", total_anom, f"({total_anom / total_n:.2%})")

    print(f"\nSaving combined dataset to: {OUTPUT_PATH}")
    combined.to_csv(OUTPUT_PATH, index=False)
    print("Done.")


if __name__ == "__main__":
    main()