import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Tuple, Any
import joblib
import json
import logging
from pathlib import Path

# Import ML libraries
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, 
    precision_recall_curve, 
    average_precision_score,
    f1_score
)
import xgboost as xgb
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants
RANDOM_STATE = 42
TEST_SIZE = 0.1  # 10% for test
VAL_SIZE = 0.1   # 10% for validation (of remaining 90% after test split)

class XGBoostAnomalyDetector:
    """XGBoost-based anomaly detector for financial transactions."""
    
    def __init__(self, db_uri: str):
        """Initialize the detector with database connection."""
        self.db_uri = db_uri
        self.engine = create_engine(db_uri)
        self.Session = sessionmaker(bind=self.engine)
        self.model = None
        self.preprocessor = None
        self.cat_stats = {}  # Store category statistics
        self.optimal_threshold = 0.5  # Default threshold
        
    def load_data(self) -> pd.DataFrame:
        """Load training data from the database."""
        logger.info("Loading training data from database...")
        query = """
        SELECT 
            amount, 
            category, 
            is_anomalous::int as label
        FROM 
            ml.training_transactions
        """
        
        with self.engine.connect() as conn:
            df = pd.read_sql(query, conn)
            
        logger.info(f"Loaded {len(df)} transactions")
        logger.info(f"Class distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def calculate_category_stats(self, df: pd.DataFrame) -> None:
        """Calculate z-score statistics for each category in the training set."""
        logger.info("Calculating category statistics...")
        self.cat_stats = df.groupby('category')['amount'].agg(['mean', 'std']).to_dict('index')
        
        # Handle categories with 0 std (replace with 1 to avoid division by zero)
        for cat, stats in self.cat_stats.items():
            if stats['std'] == 0:
                self.cat_stats[cat]['std'] = 1.0
    
    def add_zscore_feature(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add z-score feature based on category statistics."""
        logger.info("Adding z-score feature...")
        df = df.copy()
        
        def get_zscore(row):
            cat = row['category']
            if cat in self.cat_stats:
                return (row['amount'] - self.cat_stats[cat]['mean']) / self.cat_stats[cat]['std']
            return 0.0  # Default for unknown categories
            
        df['amount_zscore'] = df.apply(get_zscore, axis=1)
        return df
    
    def create_preprocessor(self) -> ColumnTransformer:
        """Create a preprocessor for the features."""
        numeric_features = ['amount', 'amount_zscore']
        categorical_features = ['category']
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ]
        )
        
        return preprocessor
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the XGBoost model."""
        logger.info("Training XGBoost model...")
        
        # Calculate scale_pos_weight (ratio of negative to positive class)
        neg = (y_train == 0).sum()
        pos = (y_train == 1).sum()
        scale_pos_weight = neg / pos if pos > 0 else 1.0
        
        logger.info(f"Using scale_pos_weight: {scale_pos_weight:.2f}")
        
        # Create pipeline
        self.preprocessor = self.create_preprocessor()
        
        self.model = Pipeline([
            ('preprocessor', self.preprocessor),
            ('classifier', xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                eval_metric='aucpr',
                use_label_encoder=False
            ))
        ])
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        logger.info("Model training completed")
    
    def find_optimal_threshold(self, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        """Find the optimal probability threshold that maximizes F1 score on validation set."""
        logger.info("Finding optimal threshold...")
        
        # Get predicted probabilities for the positive class
        y_scores = self.model.predict_proba(X_val)[:, 1]
        
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_val, y_scores)
        
        # Calculate F1 score for each threshold
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        # Find the threshold that maximizes F1 score
        best_idx = np.argmax(f1_scores)
        self.optimal_threshold = thresholds[best_idx]
        
        logger.info(f"Optimal threshold: {self.optimal_threshold:.4f}")
        logger.info(f"Max F1 score: {f1_scores[best_idx]:.4f}")
        
        return self.optimal_threshold
    
    def evaluate_model(self, X: pd.DataFrame, y: pd.Series, dataset_name: str = "Test") -> Dict[str, float]:
        """Evaluate the model on the given dataset."""
        logger.info(f"Evaluating model on {dataset_name} set...")
        
        # Get predictions
        y_pred_proba = self.model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= self.optimal_threshold).astype(int)
        
        # Calculate metrics
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)
        auprc = average_precision_score(y, y_pred_proba)
        
        # Log metrics
        logger.info(f"{dataset_name} Classification Report:")
        logger.info(classification_report(y, y_pred, zero_division=0))
        logger.info(f"{dataset_name} AUPRC: {auprc:.4f}")
        
        # Return metrics
        metrics = {
            'precision': report['1']['precision'],
            'recall': report['1']['recall'],
            'f1': report['1']['f1-score'],
            'auprc': auprc,
            'threshold': self.optimal_threshold
        }
        
        return metrics
    
    def save_model(self, output_dir: str = "models") -> Dict[str, str]:
        """Save the trained model, preprocessor, and metadata."""
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate model name with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"xgboost_anomaly_detector_{timestamp}"
        model_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model components
        model_path = os.path.join(model_dir, "model.joblib")
        joblib.dump(self.model, model_path)
        
        # Save category statistics
        stats_path = os.path.join(model_dir, "category_stats.json")
        with open(stats_path, 'w') as f:
            json.dump(self.cat_stats, f)
        
        # Save metadata
        metadata = {
            'model_name': 'XGBoostAnomalyDetector',
            'timestamp': timestamp,
            'optimal_threshold': self.optimal_threshold,
            'features': ['amount', 'category', 'amount_zscore'],
            'categorical_features': ['category'],
            'numeric_features': ['amount', 'amount_zscore']
        }
        
        metadata_path = os.path.join(model_dir, "metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {model_dir}")
        
        return {
            'model_dir': model_dir,
            'model_path': model_path,
            'stats_path': stats_path,
            'metadata_path': metadata_path
        }
    
    def train_evaluate_save(self) -> Dict[str, Any]:
        """Complete training pipeline: load data, train, evaluate, and save model."""
        # Load and prepare data
        df = self.load_data()
        
        # Split into train, validation, and test sets (80/10/10)
        train_df, test_df = train_test_split(
            df, 
            test_size=TEST_SIZE, 
            random_state=RANDOM_STATE,
            stratify=df['label']
        )
        
        train_df, val_df = train_test_split(
            train_df,
            test_size=VAL_SIZE/(1-TEST_SIZE),  # Adjust for the 10% already taken by test
            random_state=RANDOM_STATE,
            stratify=train_df['label']
        )
        
        # Calculate category statistics on training data only
        self.calculate_category_stats(train_df)
        
        # Add z-score features
        train_df = self.add_zscore_feature(train_df)
        val_df = self.add_zscore_feature(val_df)
        test_df = self.add_zscore_feature(test_df)
        
        # Prepare features and target
        feature_cols = ['amount', 'category', 'amount_zscore']
        X_train, y_train = train_df[feature_cols], train_df['label']
        X_val, y_val = val_df[feature_cols], val_df['label']
        X_test, y_test = test_df[feature_cols], test_df['label']
        
        # Train model
        self.train_model(X_train, y_train)
        
        # Find optimal threshold on validation set
        self.find_optimal_threshold(X_val, y_val)
        
        # Evaluate on all sets
        train_metrics = self.evaluate_model(X_train, y_train, "Training")
        val_metrics = self.evaluate_model(X_val, y_val, "Validation")
        test_metrics = self.evaluate_model(X_test, y_test, "Test")
        
        # Save the model
        save_info = self.save_model()
        
        # Save evaluation results
        results = {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'test_metrics': test_metrics,
            'model_info': save_info,
            'class_distribution': {
                'train': dict(y_train.value_counts()),
                'val': dict(y_val.value_counts()),
                'test': dict(y_test.value_counts())
            }
        }
        
        # Save results to file
        results_path = os.path.join(save_info['model_dir'], 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Training and evaluation completed. Results saved to {results_path}")
        
        return results


def main():
    # Get database URI from environment variable
    db_uri = os.getenv('DATABASE_URL')
    if not db_uri:
        raise ValueError("DATABASE_URL environment variable not set")
    
    # Initialize and run the trainer
    trainer = XGBoostAnomalyDetector(db_uri)
    results = trainer.train_evaluate_save()
    
    # Print final metrics
    print("\nTraining completed successfully!")
    print("Test Metrics:")
    print(f"  Precision: {results['test_metrics']['precision']:.4f}")
    print(f"  Recall:    {results['test_metrics']['recall']:.4f}")
    print(f"  F1 Score:  {results['test_metrics']['f1']:.4f}")
    print(f"  AUPRC:     {results['test_metrics']['auprc']:.4f}")
    print(f"  Threshold: {results['test_metrics']['threshold']:.4f}")
    print(f"\nModel saved to: {results['model_info']['model_dir']}")


if __name__ == "__main__":
    main()
