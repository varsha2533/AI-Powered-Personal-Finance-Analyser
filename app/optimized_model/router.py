import logging
from functools import lru_cache
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db import get_db
from app import crud, schemas
from app.api_routes import get_current_user

# ============================
# ML + SHAP imports
# ============================
from ml_final2.shap_xgb_v7 import (
    load_model_and_data,
    build_explainer,
    explain_single_transaction,
    FEATURE_COLS,
    THRESHOLD,
)

# ============================
# Gemini NLP (optional but enabled)
# ============================
try:
    from ml_final2.nlp_explanations_gemini_v7 import generate_nlp_explanation
    HAS_NLP = True
except Exception as e:
    HAS_NLP = False
    print(f"[NLP] Gemini unavailable: {e}")

# ============================
# Logging
# ============================
logger = logging.getLogger("ml_router")

# ============================
# FastAPI Router
# ============================
router = APIRouter(prefix="/ml", tags=["Machine Learning"])

# =====================================================
# Load model + explainer ONCE (cached)
# =====================================================
@lru_cache()
def load_shap_stack():
    """
    Loads:
      - trained XGB-V7 model
      - feature template (31 cols)
      - SHAP TreeExplainer (safe mode)

    Cached to avoid repeated heavy loads.
    """
    logger.info("[ML] Loading XGB-V7 model + SHAP")

    model, X_template = load_model_and_data()
    explainer = build_explainer(model, X_template)

    logger.info(
        "[ML] Loaded model with %d features", X_template.shape[1]
    )

    return explainer, model, X_template


# =====================================================
# Rule layer (lightweight safety net)
# =====================================================
ESSENTIAL_CATEGORIES = {"Groceries", "Healthcare", "Utilities"}

def apply_rule_layer(req: Dict[str, Any]) -> Tuple[bool, int, List[str]]:
    flags: List[str] = []
    score = 0

    amount = float(req.get("amount", 0.0) or 0.0)
    category = (req.get("category") or "").strip()
    ts_str = req.get("timestamp")

    hour = None
    is_night = False

    if ts_str:
        try:
            ts = pd.to_datetime(ts_str)
            hour = ts.hour
            is_night = hour in [0, 1, 2, 3, 4, 5, 23]
        except Exception:
            pass

    if amount >= 50000:
        flags.append("VERY_HIGH_AMOUNT")
        score += 2

    if is_night and amount >= 20000:
        flags.append("HIGH_AMOUNT_AT_NIGHT")
        score += 2

    if category in ESSENTIAL_CATEGORIES and amount >= 30000:
        flags.append("ESSENTIAL_HIGH_VALUE")
        score += 1

    return score >= 2, score, flags


# =====================================================
# Feature builder (ENSURES 31 FEATURES ALWAYS)
# =====================================================
def build_feature_row_from_request(
    req: Dict[str, Any],
    X_template: pd.DataFrame,
    db: Session,
    user_id: int,
) -> pd.DataFrame:

    row = {col: 0.0 for col in X_template.columns}

    amount = float(req.get("amount", 0.0) or 0.0)
    category = (req.get("category") or "").strip()
    ts_str = req.get("timestamp")

    row["amount"] = amount
    row["user_id"] = float(user_id)
    row["log_amount"] = np.log1p(amount) if amount > 0 else 0.0

    # ---- time features ----
    ts = None
    if ts_str:
        try:
            ts = pd.to_datetime(ts_str)
            if getattr(ts, "tz", None) is not None:
                ts = ts.tz_localize(None)
        except Exception:
            ts = None

    if ts is not None:
        row["hour"] = ts.hour
        row["day_of_week"] = ts.weekday()
        row["day_of_month"] = ts.day
        row["month"] = ts.month
        row["is_weekend"] = 1.0 if ts.weekday() >= 5 else 0.0
        row["is_night"] = 1.0 if ts.hour in [0,1,2,3,4,5,23] else 0.0

    # ---- user history ----
    txns = crud.list_transactions(db, user_id=user_id, limit=5000)

    if txns:
        amounts = np.array([float(t.amount or 0.0) for t in txns])
        row["user_tx_count"] = float(len(amounts))

        if len(amounts) > 0:
            mean = float(np.mean(amounts))
            std = float(np.std(amounts))
            row["user_mean_amount"] = mean
            row["user_std_amount"] = std
            if std > 0:
                row["user_amount_z"] = (amount - mean) / std
            row["amount_to_user_mean"] = amount - mean

        timestamps = []
        for t in txns:
            try:
                ts_i = pd.to_datetime(t.timestamp)
                if getattr(ts_i, "tz", None) is not None:
                    ts_i = ts_i.tz_localize(None)
                timestamps.append(ts_i)
            except Exception:
                pass

        if len(timestamps) > 1 and ts is not None:
            ts_sorted = np.sort(np.array(timestamps, dtype="datetime64[ns]"))
            gaps = np.diff(ts_sorted.astype("int64")) / 1e9
            median_gap = float(np.median(gaps))
            row["user_median_gap"] = median_gap
            last_gap = float((ts - ts_sorted[-1]).total_seconds())
            row["time_since_last_tx"] = last_gap
            row["gap_to_user_median"] = last_gap - median_gap

    # ---- category stats ----
    if txns and category:
        cat_txns = [t for t in txns if (t.category or "").strip() == category]
        if cat_txns:
            cat_amounts = np.array([float(t.amount or 0.0) for t in cat_txns])
            mean = float(np.mean(cat_amounts))
            std = float(np.std(cat_amounts))
            row["cat_mean_amount"] = mean
            row["cat_std_amount"] = std
            if std > 0:
                row["cat_amount_z"] = (amount - mean) / std
            row["amount_to_cat_mean"] = amount - mean

    # ---- interactions ----
    row["abs_user_amount_z"] = abs(row.get("user_amount_z", 0.0))
    row["abs_cat_amount_z"] = abs(row.get("cat_amount_z", 0.0))
    row["night_x_amount"] = row.get("is_night", 0.0) * amount
    row["weekend_x_amount"] = row.get("is_weekend", 0.0) * amount
    row["high_gap_x_amount"] = row.get("gap_to_user_median", 0.0) * amount

    # ---- FINAL SAFE PACKING (31 FEATURES) ----
    X_row = pd.DataFrame(
        [[row[col] for col in X_template.columns]],
        columns=X_template.columns,
    )

    return X_row


# =====================================================
# Predict + SHAP + Gemini + Save
# =====================================================
@router.post("/predict_and_save", status_code=status.HTTP_200_OK)
def predict_and_save(
    req: Dict[str, Any],
    db: Session = Depends(get_db),
    current_user: schemas.UserInDB = Depends(get_current_user),
):
    try:
        explainer, model, X_template = load_shap_stack()
    except Exception as e:
        logger.error(f"[ML] Load failed: {e}")
        raise HTTPException(500, "ML model not available")

    X_row = build_feature_row_from_request(req, X_template, db, current_user.id)

    try:
        shap_result = explain_single_transaction(explainer, model, X_row)
    except Exception as e:
        logger.error(f"[SHAP] Failed: {e}")
        raise HTTPException(500, "SHAP explanation failed")

    prob = float(shap_result["pred_proba"])
    model_is_anomaly = bool(shap_result["pred_label"])

    rule_is_anomaly, rule_score, rule_flags = apply_rule_layer(req)
    final_is_anomaly = model_is_anomaly or rule_is_anomaly

    # ---- Gemini NLP ----
    nlp_text = None
    if HAS_NLP:
        try:
            nlp_text = generate_nlp_explanation(
                shap_explanation={
                    **shap_result,
                    "final_is_anomaly": final_is_anomaly,
                },
                transaction_context=req,
                language="en",
                detail_level="medium",
            )
        except Exception as e:
            logger.error(f"[NLP] Gemini failed: {e}")

    return {
        "prediction": {
            "is_anomaly": final_is_anomaly,
            "probability": prob,
            "threshold": THRESHOLD,
            "model_version": "xgb_v7_basic",
            "model_is_anomaly": model_is_anomaly,
            "rule_is_anomaly": rule_is_anomaly,
            "rule_score": rule_score,
            "rule_flags": rule_flags,
            "features_used": FEATURE_COLS,
        },
        "shap": shap_result,
        "nlp_explanation": nlp_text,
    }
