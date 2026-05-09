import numpy as np
import pandas as pd
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    f1_score,
)

from xgboost import XGBClassifier

# ==========================
# CONFIG
# ==========================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset_v7_basic.csv"
MODEL_OUT = BASE_DIR / "xgb_v7_basic.pkl"

RANDOM_STATE = 42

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

# ==========================
# LOAD DATA
# ==========================

print(f"Loading dataset: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

X = (
    df[FEATURE_COLS]
    .apply(pd.to_numeric, errors="coerce")
    .fillna(0.0)
)

y = df["is_anomaly"].astype(int).values

print("X shape:", X.shape)
print("y shape:", y.shape)

# ==========================
# TRAIN / VAL / TEST SPLIT
# ==========================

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

print("\nSplit sizes:")
print("Train:", X_train.shape)
print("Val:  ", X_val.shape)
print("Test: ", X_test.shape)

# ==========================
# HANDLE CLASS IMBALANCE
# ==========================

pos = (y_train == 1).sum()
neg = (y_train == 0).sum()
scale_pos_weight = neg / max(pos, 1)

print("\nClass balance:")
print("Positive:", pos)
print("Negative:", neg)
print("scale_pos_weight:", scale_pos_weight)

# ==========================
# MODEL TRAINING
# ==========================

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    base_score=0.5,
    random_state=RANDOM_STATE,
    tree_method="hist",
    n_jobs=-1,
)

print("\nTraining XGBoost model...")
model.fit(X_train, y_train)

# ==========================
# VALIDATION METRICS
# ==========================

val_scores = model.predict_proba(X_val)[:, 1]
test_scores = model.predict_proba(X_test)[:, 1]

val_pr_auc = average_precision_score(y_val, val_scores)
test_pr_auc = average_precision_score(y_test, test_scores)

print("\nPR-AUC:")
print("Validation:", val_pr_auc)
print("Test:      ", test_pr_auc)

# ==========================
# THRESHOLD SEARCH (F1)
# ==========================

best_thr = 0.5
best_f1 = 0.0

for thr in np.linspace(0.05, 0.95, 19):
    preds = (val_scores >= thr).astype(int)
    f1 = f1_score(y_val, preds)
    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr

print("\nBest threshold (based on VAL F1):", round(best_thr, 3))
print("Best VAL F1:", round(best_f1, 4))

# ==========================
# FINAL TEST EVALUATION
# ==========================

y_test_pred = (test_scores >= best_thr).astype(int)

print("\nConfusion Matrix (TEST):")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report (TEST):")
print(classification_report(y_test, y_test_pred, digits=4))

# ==========================
# SAVE MODEL (PICKLE)
# ==========================

with open(MODEL_OUT, "wb") as f:
    pickle.dump(model, f)

print(f"\n✅ Model saved successfully to: {MODEL_OUT}")