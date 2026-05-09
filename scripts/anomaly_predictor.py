import os
import joblib
import json
import logging
import warnings
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine, text
from typing import Dict, Any, Tuple, Optional
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Global Variables ---
STACKING_MODEL = None
IF_MODEL = None
EMBEDDER_MODEL = None
CAT_STATS = None
EMBEDDER_MAP = None
EMBEDDER_SCALER = None

# --- Configuration ---
MODEL_DIR = "models/ensemble_lstm_ultimate_v1"
DB_URI = os.getenv("DATABASE_URL")
TIMESTAMP_COLUMN = 'timestamp'
SEQUENCE_LENGTH = 15
BEHAVIORAL_FEATURES = 16

# Final Optimized Thresholds
T_AUTO_BLOCK = 0.6600
T_REVIEW = 0.4567

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Configuration (Must match your saved model) ---
MODEL_DIR = "models/ensemble_lstm_ultimate_v1" 
DB_URI = os.getenv("DATABASE_URL")
TIMESTAMP_COLUMN = 'timestamp' 

# Final Optimized Thresholds
T_AUTO_BLOCK = 0.6600
T_REVIEW = 0.4567

# --- Global Artifacts (Loaded once) ---
STACKING_MODEL = None
IF_MODEL = None
EMBEDDER_MODEL = None
CAT_STATS = None
EMBEDDER_MAP = None
EMBEDDER_SCALER = None

SEQUENCE_LENGTH = 15 
BEHAVIORAL_FEATURES = 16 

def load_artifacts() -> None:
    """Loads all models and statistics needed for real-time inference."""
    global STACKING_MODEL, IF_MODEL, EMBEDDER_MODEL, CAT_STATS, EMBEDDER_MAP, EMBEDDER_SCALER
    
    if STACKING_MODEL is not None:
        return  # Already loaded
    
    required_files = [
        os.path.join(MODEL_DIR, "stacking_pipeline.pkl"),
        os.path.join(MODEL_DIR, "if_model.pkl"),
        os.path.join(MODEL_DIR, "embedder_model.keras"),
        os.path.join(MODEL_DIR, "artifacts.json")
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}")
    
    required_files = [
        os.path.join(MODEL_DIR, "stacking_pipeline.pkl"),
        os.path.join(MODEL_DIR, "if_model.pkl"),
        os.path.join(MODEL_DIR, "embedder_model.keras"),
        os.path.join(MODEL_DIR, "artifacts.json")
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}")
    
    try:
        logger.info("Loading production models and artifacts...")
        
        # Load models
        STACKING_MODEL = joblib.load(required_files[0])
        IF_MODEL = joblib.load(required_files[1])
        EMBEDDER_MODEL = tf.keras.models.load_model(required_files[2], compile=False)
        
        # Load artifacts
        with open(required_files[3], 'r') as f:
            artifacts = json.load(f)
        
        # Validate required artifacts
        required_artifacts = ['cat_stats', 'category_map', 'scaler_params']
        for artifact in required_artifacts:
            if artifact not in artifacts:
                raise ValueError(f"Missing required artifact: {artifact}")
        
        CAT_STATS = artifacts['cat_stats']
        EMBEDDER_MAP = artifacts['category_map']
        
        # Initialize and configure scaler
        scaler_params = artifacts['scaler_params']
        data_min = np.array(scaler_params['min'])
        data_max = np.array(scaler_params['max'])
        
        EMBEDDER_SCALER = MinMaxScaler()
        EMBEDDER_SCALER.data_min_ = data_min
        EMBEDDER_SCALER.data_max_ = data_max
        EMBEDDER_SCALER.scale_ = data_max - data_min
        EMBEDDER_SCALER.min_ = data_min
        EMBEDDER_SCALER.n_features_in_ = len(data_min)
        
        logger.info("All production models and artifacts loaded successfully.")
        
    except Exception as e:
        logger.error(f"Failed to load production artifacts: {str(e)}")
        # Reset globals to ensure clean state on retry
        STACKING_MODEL = IF_MODEL = EMBEDDER_MODEL = None
        CAT_STATS = EMBEDDER_MAP = EMBEDDER_SCALER = None
        raise

# --- Feature Calculation Functions ---

def calculate_zscore(row: pd.Series) -> float:
    """Calculates the Z-score using saved category statistics."""
    cat = row['category']
    amount = row['amount']
    if cat in CAT_STATS:
        mean = CAT_STATS[cat]['mean']
        std = CAT_STATS[cat]['std']
        if std > 0:
            return (amount - mean) / std
    return 0.0

def calculate_velocity(history_df: pd.DataFrame, current_ts: datetime) -> Tuple[float, float]:
    """Calculates amount sum and transaction count in the last 1 hour."""
    
    one_hour_ago = current_ts - timedelta(hours=1)
    recent_txns = history_df[
        (history_df[TIMESTAMP_COLUMN] >= one_hour_ago) & 
        (history_df[TIMESTAMP_COLUMN] < current_ts)
    ]
    
    amt_sum_last_1h = recent_txns['amount'].sum()
    tx_count_last_1h = len(recent_txns)
    
    return float(amt_sum_last_1h), float(tx_count_last_1h)

def generate_embedding_features(history_df: pd.DataFrame) -> np.ndarray:
    """Generates the 16 behavioral features using the LSTM model."""
    
    history_df = history_df.sort_values(by=TIMESTAMP_COLUMN).copy()
    history_df['time_delta'] = history_df[TIMESTAMP_COLUMN].diff().dt.total_seconds().fillna(0)
    history_df['time_delta'] = history_df['time_delta'].apply(lambda x: min(x, 86400))
    
    num_cols = ['amount', 'time_delta']
    
    # Suppress warnings during transformation
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        history_df[num_cols] = EMBEDDER_SCALER.transform(history_df[num_cols])

    history_df['category_id'] = history_df['category'].map(EMBEDDER_MAP).fillna(0).astype(int)

    seq_data = history_df[['category_id', 'amount', 'time_delta']].values.tolist()
    sequences = seq_data[max(0, len(seq_data) - SEQUENCE_LENGTH):]
    
    padded_sequence = pad_sequences([sequences], maxlen=SEQUENCE_LENGTH, padding='pre', dtype='float32')[0]
    
    X_cat = np.array([padded_sequence[:, 0].astype(int)])
    X_num = np.array([padded_sequence[:, 1:]])
    
    embedding_features = EMBEDDER_MODEL.predict({'cat_input': X_cat, 'num_input': X_num}, verbose=0)
    
    return embedding_features[0]

# --- Main Predictor Function ---

def validate_inputs(new_tx: Dict[str, Any], user_history_df: pd.DataFrame) -> None:
    """Validates input data for prediction."""
    required_fields = ['amount', 'category', 'user_id', TIMESTAMP_COLUMN]
    for field in required_fields:
        if field not in new_tx:
            raise ValueError(f"Missing required field in transaction: {field}")
    
    if not isinstance(user_history_df, pd.DataFrame):
        raise TypeError("user_history_df must be a pandas DataFrame")

def predict_single_transaction(new_tx: Dict[str, Any], user_history_df: pd.DataFrame) -> Dict[str, Any]:
    """Predicts the anomaly score for a single new transaction."""
    try:
        validate_inputs(new_tx, user_history_df)
        load_artifacts()

        # 1. Prepare Base DataFrame & Time Features (Complete Feature Set)
        tx_df = pd.DataFrame([new_tx])
        try:
            tx_df[TIMESTAMP_COLUMN] = pd.to_datetime(tx_df[TIMESTAMP_COLUMN])
        except Exception as e:
            raise ValueError(f"Invalid timestamp format: {e}")
        
        # Calculate ALL time features expected by the final stacking model
        tx_df['hour'] = tx_df[TIMESTAMP_COLUMN].dt.hour
        tx_df['day_of_week'] = tx_df[TIMESTAMP_COLUMN].dt.dayofweek
        tx_df['day_of_month'] = tx_df[TIMESTAMP_COLUMN].dt.day 
        tx_df['month'] = tx_df[TIMESTAMP_COLUMN].dt.month       
        tx_df['is_weekend'] = (tx_df['day_of_week'] >= 5).astype(int)
        
        # 2. Add Z-Score and Velocity Features
        tx_df['amount_zscore'] = calculate_zscore(tx_df.iloc[0])
        amt_sum_1h, tx_count_1h = calculate_velocity(user_history_df, tx_df[TIMESTAMP_COLUMN].iloc[0])
        tx_df['amt_sum_last_1h'] = amt_sum_1h
        tx_df['tx_count_last_1h'] = tx_count_1h
        
        # 3. Isolation Forest Score
        if_features = ['amount', 'amount_zscore', 'hour', 'day_of_week', 'amt_sum_last_1h', 'tx_count_last_1h']
        tx_df['if_anomaly_score'] = IF_MODEL.decision_function(tx_df[if_features])[0]
        
        # 4. Behavioral Embedding
        full_sequence_df = pd.concat([user_history_df, tx_df], ignore_index=True)
        embed_features = generate_embedding_features(full_sequence_df)
        
        for i, val in enumerate(embed_features):
            tx_df[f'embed_feat_{i}'] = val
            
        # 5. Prepare final feature set (X_predict MUST contain all ~32 features)
        X_predict = tx_df.drop(
            columns=['id', 'user_id', TIMESTAMP_COLUMN], 
            errors='ignore'
        )
        
        # 6. Final Prediction
        proba = STACKING_MODEL.predict_proba(X_predict)[:, 1][0]

        # 7. Make operational decision
        if proba >= T_AUTO_BLOCK:
            decision = "BLOCK"
            confidence = "High (94.6% Precision)"
        elif proba >= T_REVIEW:
            decision = "HUMAN REVIEW"
            confidence = f"Moderate (80.4% Recall Goal, {proba*100:.1f}% confidence)"
        else:
            decision = "ALLOW"
            confidence = "Low Risk"
            
        logger.info(f"Transaction decision: {decision} (Score: {proba:.4f})")

        return {
            "anomaly_probability": float(proba),
            "decision": decision,
            "confidence": confidence,
            "threshold_block": T_AUTO_BLOCK,
            "threshold_review": T_REVIEW
        }
        
    except Exception as e:
        logger.error(f"Error in predict_single_transaction: {str(e)}")
        # Return a safe, non-blocking default in case of any production error
        return {
            "anomaly_probability": 0.0,
            "decision": "ALLOW",
            "confidence": "Low (Prediction Error)",
            "threshold_block": T_AUTO_BLOCK,
            "threshold_review": T_REVIEW
        }

# --- Example Usage (for testing) ---

def run_example():
    """Simulates loading data and predicting new transactions with various scenarios."""
    
    # We must explicitly import warnings here since it's used in the helper functions
    global warnings
    import warnings 
    
    # Simulating a user history DataFrame (amounts in INR)
    example_history = {
        'id': [1, 2, 3],
        'amount': [2500.0, 35000.0, 1800.0],  # Realistic INR amounts
        'category': ['Groceries', 'Rent', 'Groceries'],
        'user_id': [101, 101, 101],
        TIMESTAMP_COLUMN: [
            datetime.now() - timedelta(hours=2), 
            datetime.now() - timedelta(minutes=45), 
            datetime.now() - timedelta(minutes=5)
        ]
    }
    history_df = pd.DataFrame(example_history)
    
    test_cases = [
        {
            'id': 4,
            'amount': 150000.0,  # High Value travel booking in INR, likely anomaly
            'category': 'Travel',
            'user_id': 101,
            TIMESTAMP_COLUMN: datetime.now()
        },
        {
            'id': 5,
            'amount': 1500.0,    # Normal grocery amount in INR, low risk
            'category': 'Groceries',
            'user_id': 101,
            TIMESTAMP_COLUMN: datetime.now()
        }
    ]
    
    print("\n=== Anomaly Detection System Test ===")
    for i, tx in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i}: {tx['category']} of ₹{tx['amount']:,.2f} ---")
        result = predict_single_transaction(tx, history_df)
        print(json.dumps(result, indent=2))
    
    print("\nTest complete.")
    
if __name__ == "__main__":
    try:
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        run_example()
    except ImportError as e:
        print(f"Error: {e}. Please ensure TensorFlow, pandas, and scikit-learn are installed.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")