import os
import joblib
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, classification_report, average_precision_score

# --- Configuration (Must match your successful run) ---
TIMESTAMP_COLUMN = 'timestamp'
DB_URI = os.getenv("DATABASE_URL")
# NOTE: Update the model file name to match the final save
MODEL_FILE = "models/anomaly_detection_model.pkl" 
TARGET_RECALL = 0.80 # Target 80% Recall for the review queue
F1_OPTIMAL_THRESHOLD = 0.66 # F1-optimal threshold observed in your logs

def load_data_for_evaluation(engine):
    """Loads all data, combines real/synthetic, and performs necessary feature engineering."""
    
    # --- 1. Load Data ---
    # Load Real Data
    real_tx_query = f"SELECT id, amount, category, user_id, {TIMESTAMP_COLUMN} as ts FROM transactions"
    real_df = pd.read_sql(text(real_tx_query), engine)
    real_anom_query = "SELECT DISTINCT transaction_id FROM anomalies"
    real_anom_ids = pd.read_sql(text(real_anom_query), engine)

    # Load Synthetic Data (Assuming your synthesis script created these tables)
    synth_tx_query = f"SELECT id, amount, category, user_id, ts, is_anomaly FROM synthetic_transactions_v2"
    synth_df = pd.read_sql(text(synth_tx_query), engine)
    synth_anom_ids = synth_df[synth_df['is_anomaly']]['id'].rename('transaction_id')

    # Prepare Real Data for Merge
    real_df['is_anomaly'] = real_df.merge(
        real_anom_ids, left_on='id', right_on='transaction_id', how='left'
    )['transaction_id'].notna()
    real_df['is_anomaly'] = real_df['is_anomaly'].astype(bool) # Ensure boolean type
    real_df['ts'] = pd.to_datetime(real_df['ts'])

    # Combine Real and Synthetic Data (excluding helper columns from synth_df if they exist)
    synth_df = synth_df.rename(columns={'ts': TIMESTAMP_COLUMN}) # Ensure 'ts' column is named correctly
    synth_df[TIMESTAMP_COLUMN] = pd.to_datetime(synth_df[TIMESTAMP_COLUMN])

    df = pd.concat([
        real_df.drop(columns=['transaction_id'], errors='ignore'), 
        synth_df
    ], ignore_index=True)

    # NOTE: The actual training involved complex feature creation (Z-score, Velocity, etc.)
    # For this script to work, the model object MUST contain the full preprocessing pipeline.
    # We will trust the pipeline is saved inside the model file and assume its 'fit' step
    # learned the necessary statistics (like Z-score means/stds). 

    # --- 2. Feature Engineering Stub (Data Prep for Splitting) ---
    df['ts'] = pd.to_datetime(df[TIMESTAMP_COLUMN])
    df = df.drop_duplicates(subset=['id'], keep='first').dropna(subset=['amount', 'category', 'user_id', TIMESTAMP_COLUMN])
    
    y = df['is_anomaly']

    # --- 3. Replicate Train/Test Split ---
    # We MUST split the data exactly as it was split during training to get the true Test Set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        df, y, test_size=0.10, random_state=42, stratify=y
    )
    
    # We will use the Test Set for final evaluation, as this is the most honest assessment
    X_test_feats = X_test.drop(columns=['id', 'is_anomaly', 'user_id', TIMESTAMP_COLUMN], errors='ignore')
    
    # The saved model pipeline must handle all feature engineering steps automatically
    return X_test_feats, y_test


def evaluate_and_search(pipeline, X, y, target_recall):
    """Calculates metrics at F1-optimal threshold and searches for target recall threshold."""
    y_proba = pipeline.predict_proba(X)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, y_proba)
    
    # 1. --- Search for Target Recall Threshold (80%) ---
    idx = np.where(recall >= target_recall)[0]
    if len(idx) == 0:
        T_review = thresholds[-1] if len(thresholds) > 0 else 0.0
        P_review = precision[-1] if len(precision) > 0 else 0.0
        R_review = recall[-1] if len(recall) > 0 else 0.0
        print(f"Warning: Model could not sustain {target_recall*100:.0f}% Recall. Using max achieved recall.")
    else:
        # Find the highest precision for the given recall goal
        best_idx = idx[-1] 
        T_review = thresholds[best_idx]
        P_review = precision[best_idx]
        R_review = recall[best_idx]

    # 2. --- F1-Optimal Metrics (Based on your logged F1-Optimal Threshold) ---
    T_auto_block = F1_OPTIMAL_THRESHOLD
    y_pred_f1 = (y_proba >= T_auto_block).astype(int)
    report_f1 = classification_report(y, y_pred_f1, output_dict=True, zero_division=0, target_names=['Normal', 'Anomaly'])
    
    print("\n--- Final Operational Thresholds (on Test Set) ---")
    
    # Tier I: Auto-Block
    print(f"1. T-Auto-Block (F1-Optimal): {T_auto_block:.4f}")
    print(f"   Precision: {report_f1['Anomaly']['precision']:.4f} | Recall: {report_f1['Anomaly']['recall']:.4f}")
    
    # Tier II: Review Queue
    print(f"2. T-Review ({target_recall*100:.0f}% Recall Goal): {T_review:.4f}")
    print(f"   Achieved Precision: {P_review:.4f} | Achieved Recall: {R_review:.4f}")

def main():
    if not DB_URI:
        print("Error: DATABASE_URL environment variable not set.")
        return

    engine = create_engine(DB_URI)
    
    try:
        pipeline = joblib.load(MODEL_FILE)
        X_test, y_test = load_data_for_evaluation(engine)
        
        # NOTE: The feature columns in X_test MUST match the columns expected by the pipeline.
        # This will depend on the exact column names generated by your previous complex FE logic.
        
        # Since we cannot replicate the exact feature column set without the full training script, 
        # we will use the minimal column set and accept a potential KeyError/shape error.
        
        evaluate_and_search(pipeline, X_test, y_test, TARGET_RECALL)
        
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_FILE}. Ensure the path is correct.")
    except Exception as e:
        print(f"An error occurred during evaluation: {e}")
        print("Ensure the final feature set matches what the pipeline expects.")

if __name__ == "__main__":
    main()