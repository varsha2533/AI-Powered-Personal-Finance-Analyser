import os
import sys
import pandas as pd
import numpy as np
from datetime import timedelta
from sqlalchemy import create_engine, text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configuration (Based on your schema) ---
DB_URI = os.getenv("DATABASE_URL")
TIMESTAMP_COLUMN = 'timestamp' 

def load_all_data_for_synthesis(engine) -> pd.DataFrame:
    """Loads all necessary data columns for pattern analysis."""
    logger.info("Loading all user data for pattern analysis.")
    query = f"SELECT id, amount, category, user_id, {TIMESTAMP_COLUMN} as ts FROM transactions"
    df = pd.read_sql(text(query), engine).dropna(subset=['amount', 'category', 'user_id', 'ts'])
    df['ts'] = pd.to_datetime(df['ts'])
    df['is_anomaly'] = False # Default label
    return df.sort_values(by='ts')


def generate_takeover_sequence(df: pd.DataFrame, user_a_id: str, user_b_id: str) -> pd.DataFrame | None:
    """Simulates an account takeover by blending two user histories."""
    
    df_a = df[df['user_id'] == user_a_id].sort_values('ts')
    df_b = df[df['user_id'] == user_b_id].sort_values('ts')
    
    if len(df_a) < 100 or len(df_b) < 50: return None

    history_normal = df_a.iloc[-100:].copy()
    takeover_activity = df_b.iloc[:50].copy() 
    
    # Shift U_B's timeline to start 1 minute right after U_A's last transaction
    t_a_end = history_normal['ts'].iloc[-1]
    t_b_start = takeover_activity['ts'].iloc[0]
    time_shift = t_a_end + timedelta(minutes=1) - t_b_start
    takeover_activity['ts'] += time_shift
    
    takeover_activity['is_anomaly'] = True
    
    # Assign new synthetic user ID and unique IDs
    new_user_id = f"SYN_ATO_{user_a_id}_{np.random.randint(100000)}"
    history_normal['user_id'] = new_user_id
    takeover_activity['user_id'] = new_user_id
    takeover_activity['id'] = [f"ATO_{i}_{np.random.randint(100000)}" for i in range(len(takeover_activity))]
    
    return pd.concat([history_normal, takeover_activity], ignore_index=True)


def generate_velocity_spike(df: pd.DataFrame, user_id: str, count: int = 15, interval: int = 30) -> pd.DataFrame | None:
    """Simulates a high-frequency, low-value testing spike."""
    
    df_user = df[df['user_id'] == user_id].sort_values('ts')
    if df_user.empty: return None

    base_tx_candidates = df_user[~df_user['is_anomaly'] & (df_user['amount'] < 500)]
    if base_tx_candidates.empty: return None
    
    base_tx = base_tx_candidates.sample(1).iloc[0].copy()
    spike_start_time = base_tx['ts'] + timedelta(hours=1)
    
    spike_data = []
    for i in range(count):
        new_tx = base_tx.copy()
        new_tx['ts'] = spike_start_time + timedelta(seconds=i * interval)
        new_tx['is_anomaly'] = True
        new_tx['id'] = f"SYN_VEL_{user_id}_{i}_{np.random.randint(100000)}"
        new_tx['amount'] = new_tx['amount'] * np.random.uniform(0.95, 1.05) 
        spike_data.append(new_tx)

    df_spike = pd.DataFrame(spike_data)
    
    user_history = df_user.iloc[-100:].copy()
    new_user_id = f"SYN_VEL_{user_id}_{np.random.randint(100000)}"
    user_history['user_id'] = new_user_id
    df_spike['user_id'] = new_user_id

    return pd.concat([user_history, df_spike], ignore_index=True)


def run_synthesis(num_takeovers=500, num_velocity_spikes=500) -> pd.DataFrame:
    """Main function to run synthesis and return new anomaly data."""
    logger.info("Starting synthesis of complex behavioral anomalies.")
    
    try:
        engine = create_engine(DB_URI)
        df_all = load_all_data_for_synthesis(engine)
    except Exception as e:
        logger.error(f"Failed to load data from DB: {e}")
        return pd.DataFrame()

    user_ids = df_all['user_id'].unique()
    new_data_sequences = []

    # 1. Generate Account Takeovers
    logger.info(f"Generating {num_takeovers} Account Takeover sequences...")
    for _ in range(num_takeovers):
        if len(user_ids) < 2: break
        users = np.random.choice(user_ids, size=2, replace=False)
        sequence = generate_takeover_sequence(df_all, users[0], users[1])
        if sequence is not None: new_data_sequences.append(sequence)

    # 2. Generate Velocity Spikes
    logger.info(f"Generating {num_velocity_spikes} Velocity Spike sequences...")
    for _ in range(num_velocity_spikes):
        user_id = np.random.choice(user_ids)
        spike_sequence = generate_velocity_spike(df_all, user_id)
        if spike_sequence is not None: new_data_sequences.append(spike_sequence)

    if not new_data_sequences:
        logger.warning("No new sequences were generated.")
        return pd.DataFrame()

    df_new_data = pd.concat(new_data_sequences, ignore_index=True)
    logger.info(f"Successfully synthesized {len(df_new_data)} total transactions in new sequences.")
    
    return df_new_data.drop_duplicates(subset=['id', 'ts'], keep='first')


def persist_new_data(df_new_data: pd.DataFrame):
    """Saves the new synthetic data to temporary tables."""
    logger.info("Persisting new synthetic data to DB...")
    
    try:
        engine = create_engine(DB_URI)
        
        # 1. Synthetic Transactions table
        df_new_data.to_sql('synthetic_transactions_v2', engine, if_exists='replace', index=False)
        
        # 2. Synthetic Anomalies table (for labeling)
        df_anomalies = df_new_data[df_new_data['is_anomaly']].copy()
        df_anomalies['transaction_id'] = df_anomalies['id']
        df_anomalies = df_anomalies[['transaction_id']].copy()
        df_anomalies.to_sql('synthetic_anomalies_v2', engine, if_exists='replace', index=False)
        
        logger.info("New synthetic tables created: synthetic_transactions_v2 and synthetic_anomalies_v2.")

    except Exception as e:
        logger.error(f"Failed to persist data to DB: {e}")


def main_synthesis():
    if not os.getenv("DATABASE_URL"):
        logger.error("DATABASE_URL environment variable not set.")
        sys.exit(1)
        
    df_new_data = run_synthesis()
    if not df_new_data.empty:
        persist_new_data(df_new_data)
        
    logger.info("Synthesis complete. Time to update the main training script.")


if __name__ == "__main__":
    main_synthesis()