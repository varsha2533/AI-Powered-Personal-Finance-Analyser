"""
Utility Functions for Anomaly Detection

This module provides helper functions for preprocessing transaction data
and extracting features for anomaly detection models.
"""

from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from collections import defaultdict, Counter
import re

logger = logging.getLogger(__name__)


def preprocess_transactions(transactions: List[Dict]) -> pd.DataFrame:
    """
    Preprocess transaction data for anomaly detection.
    
    This function cleans and prepares transaction data by:
    - Converting timestamps to datetime objects
    - Handling missing values
    - Normalizing categorical variables
    - Adding basic derived features
    
    Args:
        transactions: List of transaction dictionaries
        
    Returns:
        Preprocessed DataFrame
    """
    logger.info(f"Preprocessing {len(transactions)} transactions")
    
    # Convert to DataFrame
    df = pd.DataFrame(transactions)
    
    # Handle missing values
    df = _handle_missing_values(df)
    
    # Convert timestamp to datetime
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    # Add basic derived features
    df = _add_basic_features(df)
    
    # Normalize categorical variables
    df = _normalize_categoricals(df)
    
    logger.info(f"Preprocessing completed. DataFrame shape: {df.shape}")
    return df


def extract_features(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract comprehensive features for anomaly detection.
    
    This function creates a rich feature set including:
    - Transaction amount features
    - Temporal features
    - User behavior features
    - Category-based features
    - Statistical features
    
    Args:
        transactions_df: Preprocessed transaction DataFrame
        
    Returns:
        Feature DataFrame ready for ML models
    """
    logger.info("Extracting features for anomaly detection")
    
    features_df = pd.DataFrame()
    
    # Transaction amount features
    features_df = _extract_amount_features(transactions_df, features_df)
    
    # Temporal features
    features_df = _extract_temporal_features(transactions_df, features_df)
    
    # Category features
    features_df = _extract_category_features(transactions_df, features_df)
    
    # User behavior features
    features_df = _extract_user_behavior_features(transactions_df, features_df)
    
    # Statistical features
    features_df = _extract_statistical_features(transactions_df, features_df)
    
    # Handle any remaining missing values
    features_df = features_df.fillna(0)
    
    logger.info(f"Feature extraction completed. Feature count: {features_df.shape[1]}")
    return features_df


def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in transaction data.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with handled missing values
    """
    # Fill missing amounts with 0
    if 'amount' in df.columns:
        df['amount'] = df['amount'].fillna(0)
    
    # Fill missing categories with 'Unknown'
    if 'category' in df.columns:
        df['category'] = df['category'].fillna('Unknown')
    
    # Fill missing user_id with -1
    if 'user_id' in df.columns:
        df['user_id'] = df['user_id'].fillna(-1)
    
    return df


def _add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add basic derived features to transaction data.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with basic features added
    """
    # Add day of week
    if 'timestamp' in df.columns:
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['month'] = df['timestamp'].dt.month
        df['day_of_month'] = df['timestamp'].dt.day
    
    # Add amount categories
    if 'amount' in df.columns:
        df['amount_category'] = pd.cut(
            df['amount'],
            bins=[0, 100, 500, 1000, 5000, float('inf')],
            labels=['Very Low', 'Low', 'Medium', 'High', 'Very High']
        )
    
    return df


def _normalize_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize categorical variables.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with normalized categoricals
    """
    # Normalize category names
    if 'category' in df.columns:
        df['category'] = df['category'].str.lower().str.strip()
    
    return df


def _extract_amount_features(df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features related to transaction amounts.
    
    Args:
        df: Transaction DataFrame
        features_df: Features DataFrame to append to
        
    Returns:
        Updated features DataFrame
    """
    if 'amount' not in df.columns:
        return features_df
    
    # Handle negative and zero values safely
    amount_abs = df['amount'].abs()
    amount_positive = df['amount'].clip(lower=0.01)  # Clip to avoid log(0)
    
    # Basic amount features
    features_df['amount'] = df['amount']
    features_df['amount_abs'] = amount_abs
    features_df['amount_log'] = np.log1p(amount_positive)  # log1p handles 0 safely
    features_df['amount_sqrt'] = np.sqrt(amount_positive)  # sqrt of positive values only
    
    # Amount percentiles
    features_df['amount_percentile'] = df['amount'].rank(pct=True)
    
    # Sign features for negative amounts
    features_df['amount_is_negative'] = (df['amount'] < 0).astype(int)
    features_df['amount_is_zero'] = (df['amount'] == 0).astype(int)
    
    # Amount relative to category average (handle division by zero)
    if 'category' in df.columns:
        category_means = df.groupby('category')['amount'].transform('mean')
        # Add small epsilon to avoid division by zero
        features_df['amount_vs_category_mean'] = df['amount'] / (category_means + 1e-8)
    
    return features_df


def _extract_temporal_features(df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal features from transaction timestamps.
    
    Args:
        df: Transaction DataFrame
        features_df: Features DataFrame to append to
        
    Returns:
        Updated features DataFrame
    """
    if 'timestamp' not in df.columns:
        return features_df
    
    # Basic temporal features
    features_df['day_of_week'] = df['timestamp'].dt.dayofweek
    features_df['hour_of_day'] = df['timestamp'].dt.hour
    features_df['month'] = df['timestamp'].dt.month
    features_df['day_of_month'] = df['timestamp'].dt.day
    
    # Cyclical encoding for temporal features
    features_df['day_of_week_sin'] = np.sin(2 * np.pi * features_df['day_of_week'] / 7)
    features_df['day_of_week_cos'] = np.cos(2 * np.pi * features_df['day_of_week'] / 7)
    features_df['hour_of_day_sin'] = np.sin(2 * np.pi * features_df['hour_of_day'] / 24)
    features_df['hour_of_day_cos'] = np.cos(2 * np.pi * features_df['hour_of_day'] / 24)
    features_df['month_sin'] = np.sin(2 * np.pi * features_df['month'] / 12)
    features_df['month_cos'] = np.cos(2 * np.pi * features_df['month'] / 12)
    
    # Time-based flags
    features_df['is_weekend'] = (features_df['day_of_week'] >= 5).astype(int)
    features_df['is_business_hours'] = ((features_df['hour_of_day'] >= 9) & 
                                       (features_df['hour_of_day'] <= 17)).astype(int)
    features_df['is_late_night'] = ((features_df['hour_of_day'] >= 22) | 
                                   (features_df['hour_of_day'] <= 6)).astype(int)
    
    return features_df


def _extract_category_features(df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features related to transaction categories.
    
    Args:
        df: Transaction DataFrame
        features_df: Features DataFrame to append to
        
    Returns:
        Updated features DataFrame
    """
    if 'category' not in df.columns:
        return features_df
    
    # Category frequency
    category_counts = df['category'].value_counts()
    features_df['category_frequency'] = df['category'].map(category_counts)
    
    # Category encoding (simple label encoding)
    category_encoding = {cat: idx for idx, cat in enumerate(df['category'].unique())}
    features_df['category_encoded'] = df['category'].map(category_encoding)
    
    # Category amount statistics
    category_stats = df.groupby('category')['amount'].agg(['mean', 'std', 'min', 'max'])
    features_df['category_mean_amount'] = df['category'].map(category_stats['mean'])
    features_df['category_std_amount'] = df['category'].map(category_stats['std'])
    features_df['amount_vs_category_min'] = df['amount'] / (category_stats['min'] + 1e-8)
    features_df['amount_vs_category_max'] = df['amount'] / (category_stats['max'] + 1e-8)
    
    return features_df


def _extract_user_behavior_features(df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract user behavior features.
    
    Args:
        df: Transaction DataFrame
        features_df: Features DataFrame to append to
        
    Returns:
        Updated features DataFrame
    """
    if 'user_id' not in df.columns:
        return features_df
    
    # User transaction count
    user_counts = df['user_id'].value_counts()
    features_df['user_transaction_count'] = df['user_id'].map(user_counts)
    
    # User total spending
    user_totals = df.groupby('user_id')['amount'].sum()
    features_df['user_total_spending'] = df['user_id'].map(user_totals)
    
    # User average transaction amount
    user_means = df.groupby('user_id')['amount'].mean()
    features_df['user_avg_amount'] = df['user_id'].map(user_means)
    
    # User spending variance
    user_vars = df.groupby('user_id')['amount'].var()
    features_df['user_amount_variance'] = df['user_id'].map(user_vars)
    
    # User category diversity
    user_categories = df.groupby('user_id')['category'].nunique()
    features_df['user_category_diversity'] = df['user_id'].map(user_categories)
    
    return features_df


def _extract_statistical_features(df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract statistical features from the dataset.
    
    Args:
        df: Transaction DataFrame
        features_df: Features DataFrame to append to
        
    Returns:
        Updated features DataFrame
    """
    # Global statistics
    features_df['amount_vs_global_mean'] = df['amount'] / (df['amount'].mean() + 1e-8)
    features_df['amount_vs_global_std'] = (df['amount'] - df['amount'].mean()) / (df['amount'].std() + 1e-8)
    
    # Rolling statistics (if we have time series data)
    if 'timestamp' in df.columns and len(df) > 1:
        df_sorted = df.sort_values('timestamp')
        
        # Rolling mean and std
        features_df['rolling_mean_5'] = df_sorted['amount'].rolling(window=5, min_periods=1).mean()
        features_df['rolling_std_5'] = df_sorted['amount'].rolling(window=5, min_periods=1).std()
        
        # Rolling percentiles
        features_df['rolling_percentile_75'] = df_sorted['amount'].rolling(window=10, min_periods=1).quantile(0.75)
        features_df['amount_vs_rolling_75'] = df_sorted['amount'] / (features_df['rolling_percentile_75'] + 1e-8)
    
    return features_df


def calculate_anomaly_score(features: np.ndarray, model_scores: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Calculate ensemble anomaly score from multiple model predictions.
    
    Args:
        features: Feature array
        model_scores: Dictionary of model scores
        
    Returns:
        Ensemble anomaly scores
    """
    if not model_scores:
        return np.zeros(len(features))
    
    # Simple average of all model scores
    all_scores = np.array(list(model_scores.values()))
    ensemble_scores = np.mean(all_scores, axis=0)
    
    return ensemble_scores


def normalize_scores(scores: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize anomaly scores to a specific range.
    
    Args:
        scores: Raw anomaly scores
        method: Normalization method ('minmax', 'zscore', 'robust')
        
    Returns:
        Normalized scores
    """
    if method == 'minmax':
        min_score, max_score = np.min(scores), np.max(scores)
        if max_score > min_score:
            return (scores - min_score) / (max_score - min_score)
        return scores
    
    elif method == 'zscore':
        mean_score, std_score = np.mean(scores), np.std(scores)
        if std_score > 0:
            return (scores - mean_score) / std_score
        return scores
    
    elif method == 'robust':
        q25, q75 = np.percentile(scores, [25, 75])
        iqr = q75 - q25
        if iqr > 0:
            return (scores - q25) / iqr
        return scores
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def get_feature_importance(model, feature_names: List[str]) -> Dict[str, float]:
    """
    Extract feature importance from trained models.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        
    Returns:
        Dictionary mapping feature names to importance scores
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        return dict(zip(feature_names, importances))
    else:
        logger.warning("Model does not have feature_importances_ attribute")
        return {name: 0.0 for name in feature_names}


def validate_transaction_data(transactions: List[Dict]) -> Tuple[bool, List[str]]:
    """
    Validate transaction data for anomaly detection.
    
    Args:
        transactions: List of transaction dictionaries
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    if not transactions:
        errors.append("No transactions provided")
        return False, errors
    
    required_fields = ['amount', 'category', 'user_id']
    
    for i, transaction in enumerate(transactions):
        for field in required_fields:
            if field not in transaction:
                errors.append(f"Transaction {i}: Missing required field '{field}'")
        
        # Validate amount
        if 'amount' in transaction:
            amount = transaction['amount']
            if not isinstance(amount, (int, float)) or amount < 0:
                errors.append(f"Transaction {i}: Invalid amount '{amount}'")
        
        # Validate category
        if 'category' in transaction:
            category = transaction['category']
            if not isinstance(category, str) or not category.strip():
                errors.append(f"Transaction {i}: Invalid category '{category}'")
    
    return len(errors) == 0, errors
