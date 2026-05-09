# ml_final2/shap_xgb_v7.py

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "xgb_v7_basic.pkl"
DATASET_PATH = BASE_DIR / "dataset_v7_basic.csv"

THRESHOLD = 0.8

FEATURE_COLS = [
    "id", "user_id", "amount", "hour", "day_of_week", "day_of_month",
    "month", "is_weekend", "is_night",
    "user_mean_amount", "user_std_amount", "user_tx_count",
    "user_amount_z", "cat_mean_amount", "cat_std_amount", "cat_amount_z",
    "time_since_last_tx", "user_median_gap", "gap_to_user_median",
    "rolling_5_mean_amount", "rolling_5_tx_count",
    "rolling_20_mean_amount", "rolling_20_tx_count",
    "amount_to_user_mean", "amount_to_cat_mean",
    "abs_user_amount_z", "abs_cat_amount_z",
    "night_x_amount", "weekend_x_amount", "high_gap_x_amount",
    "log_amount",
]

# --------------------------------------------------
# Load model + feature template ONLY
# --------------------------------------------------
def load_model_and_data():
    print(f"Loading model from: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        model: XGBClassifier = pickle.load(f)

    print(f"Loading dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)

    X = df[FEATURE_COLS].copy()
    X = X.fillna(0.0)

    return model, X


# --------------------------------------------------
# Build SHAP explainer (SAFE MODE)
# --------------------------------------------------
def build_explainer(model: XGBClassifier, X_background: pd.DataFrame):
    # Use SMALL background to avoid std::bad_alloc
    background = X_background.sample(n=min(100, len(X_background)), random_state=42)

    explainer = shap.TreeExplainer(
        model,
        background,
        feature_perturbation="interventional",
        model_output="probability",
    )
    return explainer


# --------------------------------------------------
# Explain ONE transaction safely
# --------------------------------------------------
def explain_single_transaction(explainer, model, X_row: pd.DataFrame):
    # Ensure column order EXACTLY matches training
    X_row = X_row[FEATURE_COLS].astype(float)

    proba = float(model.predict_proba(X_row)[0, 1])
    pred_label = int(proba >= THRESHOLD)

    shap_values = explainer.shap_values(X_row)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    values = shap_values[0]

    pairs = list(zip(FEATURE_COLS, values))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)

    top_positive = [(k, float(v)) for k, v in pairs_sorted if v > 0][:5]
    top_negative = [(k, float(v)) for k, v in pairs_sorted if v < 0][:5]

    return {
        "pred_proba": proba,
        "pred_label": pred_label,
        "threshold": THRESHOLD,
        "top_positive": top_positive,
        "top_negative": top_negative,
    }