import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import pickle

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset_v7_basic.csv"
MODEL_PATH = BASE_DIR / "xgb_v7_basic.pkl"
OUT_FIG = BASE_DIR / "xgb_v7_pr_curve.png"

RANDOM_STATE = 42

# 🔐 Must match training feature order used in xgb_v7_main_basic.py
FEATURE_COLS = [
    "id",
    "user_id",
    "amount",
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_night",
    "user_mean_amount",
    "user_std_amount",
    "user_tx_count",
    "user_amount_z",
    "cat_mean_amount",
    "cat_std_amount",
    "cat_amount_z",
    "time_since_last_tx",
    "user_median_gap",
    "gap_to_user_median",
    "rolling_5_mean_amount",
    "rolling_5_tx_count",
    "rolling_20_mean_amount",
    "rolling_20_tx_count",
    "amount_to_user_mean",
    "amount_to_cat_mean",
    "abs_user_amount_z",
    "abs_cat_amount_z",
    "night_x_amount",
    "weekend_x_amount",
    "high_gap_x_amount",
    "log_amount",
]


def main():
    # -----------------------------
    # Load data
    # -----------------------------
    print(f"[PR-PLOT] Loading dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    # Target
    if "is_anomaly" not in df.columns:
        raise ValueError("Column 'is_anomaly' not found in dataset_v7_basic.csv")

    y = df["is_anomaly"].values

    # Features
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns in dataset: {missing}")

    X = df[FEATURE_COLS].copy()

    print(f"[PR-PLOT] X shape: {X.shape}, y shape: {y.shape}")

    # -----------------------------
    # Split (must match training logic)
    # 70% train, 15% val, 15% test
    # -----------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("[PR-PLOT] Splits:")
    print(f"  Train: {X_train.shape}, {y_train.shape}")
    print(f"  Val:   {X_val.shape}, {y_val.shape}")
    print(f"  Test:  {X_test.shape}, {y_test.shape}")

    # -----------------------------
    # Load trained model
    # -----------------------------
    print(f"[PR-PLOT] Loading model from: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # -----------------------------
    # Predict probabilities on TEST
    # -----------------------------
    print("[PR-PLOT] Predicting probabilities on test set...")
    y_prob = model.predict_proba(X_test)[:, 1]

    # -----------------------------
    # Precision–Recall curve
    # -----------------------------
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    print(f"[PR-PLOT] Average Precision (PR-AUC) on test: {ap:.4f}")

    # -----------------------------
    # Plot and save
    # -----------------------------
    plt.figure(figsize=(6, 4))
    plt.step(recall, precision, where="post")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall Curve (AP = {ap:.3f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(OUT_FIG, dpi=300)
    print(f"[PR-PLOT] Saved PR curve to: {OUT_FIG}")


if __name__ == "__main__":
    main()