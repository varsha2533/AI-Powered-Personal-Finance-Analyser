import pickle
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import shap

RANDOM_STATE = 42
THRESHOLD = 0.80

BASE_DIR = Path(__file__).resolve().parent.parent
ML_FINAL_DIR = BASE_DIR / "ml_final2"

MODEL_PATH = ML_FINAL_DIR / "xgb_v7_basic.pkl"
DATASET_PATH = ML_FINAL_DIR / "dataset_v7_basic.csv"

# Same 31 features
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

_model = None
_explainer = None


def _load_model_and_explainer():
    """Called once at process startup."""
    global _model, _explainer

    if _model is not None and _explainer is not None:
        return

    print(f"[XGB-V7] Loading model from {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        _model = pickle.load(f)

    print(f"[XGB-V7] Loading dataset for SHAP background from {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLS].copy()

    # Build SHAP explainer with a background sample
    bg_size = min(2000, len(X))
    background = X.sample(n=bg_size, random_state=RANDOM_STATE)
    print(f"[XGB-V7] Building TreeExplainer with background size={bg_size}")
    _explainer = shap.TreeExplainer(_model, data=background)


def _ensure_loaded():
    if _model is None or _explainer is None:
        _load_model_and_explainer()


def explain_from_features(feature_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main entrypoint for API/worker.

    feature_dict: a dict with keys matching FEATURE_COLS.
                  (You can pre-build this from DB row / request payload.)

    Returns a JSON-ready explanation dict.
    """
    _ensure_loaded()

    # Build a single-row DataFrame in the correct column order
    row_data = []
    for col in FEATURE_COLS:
        if col not in feature_dict:
            raise ValueError(f"Missing feature '{col}' in feature_dict")
        row_data.append(feature_dict[col])

    X_row = pd.DataFrame([row_data], columns=FEATURE_COLS)

    # Predict
    proba = float(_model.predict_proba(X_row)[0, 1])
    pred_label = int(proba >= THRESHOLD)

    # SHAP values
    shap_values = _explainer.shap_values(X_row)
    shap_row = shap_values[0]

    shap_dict = {
        feat: float(val)
        for feat, val in zip(FEATURE_COLS, shap_row)
    }

    # Exclude 'id' from top contributors
    shap_items_no_id = [(f, v) for f, v in shap_dict.items() if f != "id"]

    # Top positive contributors
    sorted_pos = sorted(shap_items_no_id, key=lambda x: x[1], reverse=True)
    top_positive = [f for f in sorted_pos if f[1] > 0][:5]

    # Top negative contributors
    sorted_neg = sorted(shap_items_no_id, key=lambda x: x[1])
    top_negative = [f for f in sorted_neg if f[1] < 0][:5]

    base_value = float(_explainer.expected_value)

    return {
        "pred_proba": proba,
        "pred_label": pred_label,
        "threshold": THRESHOLD,
        "base_value": base_value,
        "shap_values": shap_dict,
        "top_positive": top_positive,
        "top_negative": top_negative,
    }