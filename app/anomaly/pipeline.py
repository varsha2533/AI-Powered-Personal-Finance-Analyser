"""
Anomaly Detection Training and Inference Pipeline

This module provides a comprehensive pipeline for training anomaly detection models
and performing inference on new transactions.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from pathlib import Path
import json
import pickle
import os
from sqlalchemy.orm import Session

from .models import AnomalyDetector, IsolationForestDetector, LOFDetector, AutoEncoderDetector
from .utils import preprocess_transactions, extract_features

logger = logging.getLogger(__name__)


class AnomalyDetectionPipeline:
    """
    Main pipeline class for anomaly detection training and inference.
    
    This class orchestrates the entire anomaly detection process including
    data preprocessing, model training, threshold optimization, and inference.
    
    Features:
    - Batch and real-time anomaly detection
    - Ensemble methods across multiple models
    - Automatic threshold optimization
    - Model persistence and loading
    - Comprehensive logging and error handling
    """
    
    def __init__(self, 
                 models: Optional[List[AnomalyDetector]] = None,
                 confidence_threshold: float = 0.7,
                 model_save_path: str = "models/anomaly_detection",
                 ensemble_methods: List[str] = None):
        """
        Initialize the anomaly detection pipeline.
        
        Args:
            models: List of anomaly detection models to use
            confidence_threshold: Default confidence threshold for anomaly detection
            model_save_path: Path to save trained models
            ensemble_methods: List of supported ensemble methods
        """
        # Initialize models with TensorFlow fallback
        if models is None:
            try:
                self.models = [
                    IsolationForestDetector(contamination=0.1),
                    LOFDetector(n_neighbors=20, contamination=0.1),
                    AutoEncoderDetector(encoding_dim=32)
                ]
            except ImportError as e:
                logger.warning(f"TensorFlow not available. AutoEncoder will not work: {e}")
                self.models = [
                    IsolationForestDetector(contamination=0.1),
                    LOFDetector(n_neighbors=20, contamination=0.1)
                ]
        else:
            self.models = models
        self.confidence_threshold = confidence_threshold
        self.model_save_path = Path(model_save_path)
        self.model_save_path.mkdir(parents=True, exist_ok=True)
        
        # Supported ensemble methods
        self.ensemble_methods = ensemble_methods or ["average", "voting", "max", "weighted"]
        
        # Pipeline state
        self.trained_models = {}
        self.feature_names = []
        self.training_metrics = {}
        self.thresholds = {}
        self.last_training_time = None
        self.pipeline_version = "1.0.0"
        
        # Training configuration
        self.training_config = {
            "validation_split": 0.2,
            "target_fpr": 0.05,
            "min_training_samples": 100,
            "max_training_samples": 50000
        }
        
        logger.info(f"Initialized AnomalyDetectionPipeline with {len(self.models)} models")
    
    def train_models(self, 
                    data: Union[pd.DataFrame, List[Dict], Session] = None,
                    validation_split: float = 0.2,
                    **kwargs) -> Dict[str, Any]:
        """
        Train all anomaly detection models.
        
        Args:
            data: Training data as DataFrame, list of dictionaries, or database session
                  If None or Session, will load from database
            validation_split: Fraction of data to use for validation
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training results and metrics
        """
        logger.info("Starting model training pipeline")
        
        try:
            # Load data from database if Session is provided or data is None
            if isinstance(data, Session) or data is None:
                transactions = self._load_transactions_from_db(data)
            elif isinstance(data, pd.DataFrame):
                transactions = data.to_dict('records')
            else:
                transactions = data
            
            # Validate data
            if len(transactions) < self.training_config["min_training_samples"]:
                raise ValueError(f"Insufficient training data. Need at least {self.training_config['min_training_samples']} samples")
            
            # Limit training data if too large
            if len(transactions) > self.training_config["max_training_samples"]:
                logger.warning(f"Limiting training data from {len(transactions)} to {self.training_config['max_training_samples']} samples")
                transactions = transactions[:self.training_config["max_training_samples"]]
            
            # Prepare training data
            X, feature_names = self.prepare_training_data(transactions)
            
            # Split data for validation
            split_idx = int(len(X) * (1 - validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            
            logger.info(f"Training with {len(X_train)} samples, validating with {len(X_val)} samples")
            
            training_results = {}
            
            for model in self.models:
                logger.info(f"Training {model.name} model")
                
                try:
                    # Train the model
                    train_metrics = model.train(X_train, **kwargs)
                    
                    # Evaluate on validation set
                    val_scores = model.predict(X_val)
                    val_metrics = self._evaluate_model_performance(val_scores)
                    
                    # Store results
                    training_results[model.name] = {
                        "train_metrics": train_metrics,
                        "val_metrics": val_metrics,
                        "feature_names": feature_names,
                        "training_samples": len(X_train),
                        "validation_samples": len(X_val),
                        "training_time": datetime.now().isoformat()
                    }
                    
                    self.trained_models[model.name] = model
                    self.training_metrics[model.name] = training_results[model.name]
                    
                    logger.info(f"Successfully trained {model.name}")
                    
                except Exception as e:
                    logger.error(f"Failed to train {model.name}: {str(e)}")
                    training_results[model.name] = {"error": str(e)}
            
            # Update pipeline state
            self.feature_names = feature_names
            self.last_training_time = datetime.now().isoformat()
            
            # Optimize thresholds after training
            if self.trained_models:
                self.optimize_thresholds(transactions)
            
            logger.info(f"Training pipeline completed. {len(self.trained_models)} models trained successfully")
            return training_results
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {str(e)}")
            raise
    
    def detect_anomalies(self, 
                        data: Union[pd.DataFrame, List[Dict], Dict],
                        method: str = "ensemble",
                        ensemble_method: str = "voting",
                        **kwargs) -> Union[Dict, List[Dict]]:
        """
        Detect anomalies in transaction data.
        
        Args:
            data: Transaction data (DataFrame, list of dicts, or single dict)
            method: Detection method ("ensemble" or specific model name)
            ensemble_method: Ensemble method if using ensemble ("average", "voting", "max", "weighted")
            **kwargs: Additional detection parameters
            
        Returns:
            Anomaly detection results
        """
        logger.info(f"Starting anomaly detection with method: {method}")
        
        if not self.trained_models:
            raise ValueError("No trained models available. Run train_models() first.")
        
        try:
            # Handle single transaction vs batch
            is_single = isinstance(data, dict)
            if is_single:
                transactions = [data]
            elif isinstance(data, pd.DataFrame):
                transactions = data.to_dict('records')
            else:
                transactions = data
            
            # Prepare data
            X, _ = self.prepare_training_data(transactions)
            
            if method == "ensemble":
                results = self._ensemble_detection(X, transactions, ensemble_method, **kwargs)
            elif method in self.trained_models:
                results = self._single_model_detection(X, transactions, method, **kwargs)
            else:
                raise ValueError(f"Unknown detection method: {method}. Available: {list(self.trained_models.keys())} + 'ensemble'")
            
            # Return single result for single transaction
            if is_single:
                return results[0] if results else {}
            
            return results
            
        except Exception as e:
            logger.error(f"Anomaly detection failed: {str(e)}")
            raise
    
    def optimize_thresholds(self, 
                          data: Union[pd.DataFrame, List[Dict], Session] = None,
                          target_fpr: float = 0.05) -> Dict[str, float]:
        """
        Optimize confidence thresholds for each model.
        
        Args:
            data: Data for threshold optimization (DataFrame, list of dicts, or database session)
            target_fpr: Target false positive rate
            
        Returns:
            Dictionary mapping model names to optimized thresholds
        """
        logger.info("Optimizing confidence thresholds")
        
        if not self.trained_models:
            raise ValueError("No trained models available. Train models first.")
        
        try:
            # Load data from database if Session is provided or data is None
            if isinstance(data, Session) or data is None:
                transactions = self._load_transactions_from_db(data)
            elif isinstance(data, pd.DataFrame):
                transactions = data.to_dict('records')
            else:
                transactions = data
            
            X, _ = self.prepare_training_data(transactions)
            
            thresholds = {}
            
            for model_name, model in self.trained_models.items():
                if not model.is_trained:
                    continue
                    
                try:
                    # Get predictions
                    scores = model.predict(X)
                    
                    # Optimize threshold based on target FPR
                    threshold = self._find_optimal_threshold(scores, target_fpr)
                    thresholds[model_name] = threshold
                    
                    logger.info(f"Optimized threshold for {model_name}: {threshold:.4f}")
                    
                except Exception as e:
                    logger.error(f"Failed to optimize threshold for {model_name}: {str(e)}")
                    thresholds[model_name] = self.confidence_threshold
            
            self.thresholds = thresholds
            return thresholds
            
        except Exception as e:
            logger.error(f"Threshold optimization failed: {str(e)}")
            raise
    
    def save_pipeline(self, filepath: str = None) -> None:
        """
        Save the entire pipeline state to disk.
        
        Args:
            filepath: Path to save the pipeline (optional)
        """
        if not self.trained_models:
            raise ValueError("No trained models to save")
        
        try:
            if filepath is None:
                filepath = self.model_save_path / "anomaly_pipeline.json"
            
            # Create directory if needed (only if there's a directory path)
            dir_path = os.path.dirname(filepath)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
            
            # Save pipeline state
            pipeline_state = {
                "pipeline_version": self.pipeline_version,
                "confidence_threshold": self.confidence_threshold,
                "feature_names": self.feature_names,
                "training_metrics": self.training_metrics,
                "thresholds": self.thresholds,
                "last_training_time": self.last_training_time,
                "training_config": self.training_config,
                "model_configs": {
                    model_name: {
                        "name": model.name,
                        "training_params": model.training_params,
                        "is_trained": model.is_trained
                    }
                    for model_name, model in self.trained_models.items()
                }
            }
            
            with open(filepath, 'w') as f:
                json.dump(pipeline_state, f, indent=2, default=str)
            
            # Save individual models
            for model_name, model in self.trained_models.items():
                model_path = self.model_save_path / f"{model_name}.pkl"
                model.save_model(str(model_path))
            
            logger.info(f"Pipeline saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save pipeline: {str(e)}")
            raise
    
    def load_pipeline(self, filepath: str = None) -> None:
        """
        Load pipeline state from disk.
        
        Args:
            filepath: Path to the saved pipeline (optional)
        """
        try:
            if filepath is None:
                filepath = self.model_save_path / "anomaly_pipeline.json"
            
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Pipeline file not found: {filepath}")
            
            with open(filepath, 'r') as f:
                pipeline_state = json.load(f)
            
            # Load pipeline state
            self.pipeline_version = pipeline_state.get("pipeline_version", "1.0.0")
            self.confidence_threshold = pipeline_state["confidence_threshold"]
            self.feature_names = pipeline_state["feature_names"]
            self.training_metrics = pipeline_state["training_metrics"]
            self.thresholds = pipeline_state["thresholds"]
            self.last_training_time = pipeline_state["last_training_time"]
            self.training_config = pipeline_state.get("training_config", self.training_config)
            
            # Load individual models
            for model_name, config in pipeline_state["model_configs"].items():
                model_path = self.model_save_path / f"{model_name}.pkl"
                if model_path.exists():
                    # Recreate model instance and load
                    model_class = self._get_model_class(config["name"])
                    model = model_class(**config["training_params"])
                    model.load_model(str(model_path))
                    self.trained_models[model_name] = model
            
            logger.info(f"Pipeline loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load pipeline: {str(e)}")
            raise
    
    def status(self) -> Dict[str, Any]:
        """
        Get the current status of the pipeline.
        
        Returns:
            Dictionary containing pipeline status information
        """
        return {
            "pipeline_version": self.pipeline_version,
            "models_available": list(self.trained_models.keys()),
            "models_trained": len(self.trained_models),
            "confidence_threshold": self.confidence_threshold,
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
            "optimized_thresholds": self.thresholds,
            "last_training_time": self.last_training_time,
            "training_config": self.training_config,
            "ensemble_methods": self.ensemble_methods,
            "training_metrics": self.training_metrics
        }
    
    def _load_transactions_from_db(self, db: Session = None) -> List[Dict]:
        """
        Load transactions directly from the database.
        
        Args:
            db: Database session (optional, will create if not provided)
            
        Returns:
            List of transaction dictionaries
        """
        logger.info("Loading transactions from database")
        
        try:
            # Import here to avoid circular imports
            from app.crud import list_transactions
            from app.db import get_db
            
            # Get database session if not provided
            if db is None:
                db = next(get_db())
            
            # Fetch all transactions from database
            db_transactions = list_transactions(db, skip=0, limit=100000)  # Large limit to get all transactions
            
            if not db_transactions:
                raise ValueError("No transactions found in database")
            
            # Convert SQLAlchemy objects to dictionaries
            transactions = []
            for tx in db_transactions:
                transaction_dict = {
                    "id": tx.id,
                    "user_id": tx.user_id,
                    "amount": float(tx.amount),  # Ensure amount is float
                    "category": tx.category,
                    "timestamp": tx.timestamp.isoformat() if tx.timestamp else None
                }
                transactions.append(transaction_dict)
            
            logger.info(f"Loaded {len(transactions)} transactions from database")
            return transactions
            
        except Exception as e:
            logger.error(f"Failed to load transactions from database: {str(e)}")
            raise
    
    def prepare_training_data(self, transactions: List[Dict]) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare training data from transaction records.
        
        Args:
            transactions: List of transaction dictionaries
            
        Returns:
            Tuple of (features_array, feature_names)
        """
        logger.info(f"Preparing training data from {len(transactions)} transactions")
        
        # Preprocess transactions
        processed_data = preprocess_transactions(transactions)
        
        # Extract features
        features_df = extract_features(processed_data)
        
        # If we already have feature names from training, ensure consistency
        if self.feature_names:
            # Add missing columns with default values
            for feature in self.feature_names:
                if feature not in features_df.columns:
                    features_df[feature] = 0.0
            
            # Reorder columns to match training order
            features_df = features_df[self.feature_names]
        else:
            # First time training - set feature names
            self.feature_names = features_df.columns.tolist()
        
        # Convert to numpy array
        features_array = features_df.values
        
        logger.info(f"Prepared {features_array.shape[0]} samples with {features_array.shape[1]} features")
        return features_array, self.feature_names
    
    def _ensemble_detection(self, 
                          X: np.ndarray, 
                          transactions: List[Dict], 
                          method: str,
                          **kwargs) -> List[Dict]:
        """
        Perform ensemble anomaly detection.
        
        Args:
            X: Feature array
            transactions: Original transaction data
            method: Ensemble method
            **kwargs: Additional parameters
            
        Returns:
            List of detection results
        """
        # Get predictions from all models
        model_predictions = {}
        for model_name, model in self.trained_models.items():
            if model.is_trained:
                scores = model.predict(X)
                probabilities = model.predict_proba(X)
                model_predictions[model_name] = {
                    "scores": scores,
                    "probabilities": probabilities
                }
        
        # Combine predictions using ensemble method
        ensemble_scores = self._combine_predictions(model_predictions, method)
        
        # Apply thresholds and create results
        results = []
        for i, transaction in enumerate(transactions):
            anomaly_result = {
                "transaction_id": transaction.get("id"),
                "user_id": transaction.get("user_id"),
                "amount": transaction.get("amount"),
                "category": transaction.get("category"),
                "timestamp": transaction.get("timestamp"),
                "ensemble_score": float(ensemble_scores[i]),
                "is_anomaly": ensemble_scores[i] > self.confidence_threshold,
                "confidence": float(ensemble_scores[i]),
                "detection_method": f"ensemble_{method}",
                "model_predictions": {
                    model_name: {
                        "score": float(pred["scores"][i]),
                        "probability": float(pred["probabilities"][i])
                    }
                    for model_name, pred in model_predictions.items()
                },
                "detection_timestamp": datetime.now().isoformat()
            }
            results.append(anomaly_result)
        
        return results
    
    def _single_model_detection(self, 
                              X: np.ndarray, 
                              transactions: List[Dict], 
                              model_name: str,
                              **kwargs) -> List[Dict]:
        """
        Perform single model anomaly detection.
        
        Args:
            X: Feature array
            transactions: Original transaction data
            model_name: Name of the model to use
            **kwargs: Additional parameters
            
        Returns:
            List of detection results
        """
        model = self.trained_models[model_name]
        scores = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Get threshold for this model
        threshold = self.thresholds.get(model_name, self.confidence_threshold)
        
        results = []
        for i, transaction in enumerate(transactions):
            anomaly_result = {
                "transaction_id": transaction.get("id"),
                "user_id": transaction.get("user_id"),
                "amount": transaction.get("amount"),
                "category": transaction.get("category"),
                "timestamp": transaction.get("timestamp"),
                "model_score": float(scores[i]),
                "is_anomaly": scores[i] > threshold,
                "confidence": float(probabilities[i]),
                "detection_method": model_name,
                "threshold_used": float(threshold),
                "detection_timestamp": datetime.now().isoformat()
            }
            results.append(anomaly_result)
        
        return results
    
    def _combine_predictions(self, 
                           model_predictions: Dict[str, Dict],
                           method: str) -> np.ndarray:
        """
        Combine predictions from multiple models.
        
        Args:
            model_predictions: Dictionary of model predictions
            method: Ensemble method
            
        Returns:
            Combined prediction scores
        """
        if method == "average":
            scores = np.mean([pred["scores"] for pred in model_predictions.values()], axis=0)
        elif method == "max":
            scores = np.max([pred["scores"] for pred in model_predictions.values()], axis=0)
        elif method == "voting":
            # Simple voting based on threshold
            votes = np.zeros(len(next(iter(model_predictions.values()))["scores"]))
            for pred in model_predictions.values():
                votes += (pred["scores"] > self.confidence_threshold).astype(int)
            scores = votes / len(model_predictions)
        elif method == "weighted":
            # Weighted average based on model performance
            weights = [1.0] * len(model_predictions)  # Equal weights for now
            scores = np.average([pred["scores"] for pred in model_predictions.values()], 
                              weights=weights, axis=0)
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
        
        return scores
    
    def _evaluate_model_performance(self, scores: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance metrics.
        
        Args:
            scores: Anomaly scores from the model
            
        Returns:
            Dictionary of performance metrics
        """
        return {
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "percentile_95": float(np.percentile(scores, 95)),
            "percentile_99": float(np.percentile(scores, 99))
        }
    
    def _find_optimal_threshold(self, scores: np.ndarray, target_fpr: float) -> float:
        """
        Find optimal threshold based on target false positive rate.
        
        Args:
            scores: Anomaly scores
            target_fpr: Target false positive rate
            
        Returns:
            Optimal threshold value
        """
        # Simple percentile-based threshold
        threshold = np.percentile(scores, (1 - target_fpr) * 100)
        return float(threshold)
    
    def _get_model_class(self, model_name: str) -> type:
        """
        Get model class by name.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Model class
        """
        model_classes = {
            "IsolationForest": IsolationForestDetector,
            "LOF": LOFDetector,
            "AutoEncoder": AutoEncoderDetector
        }
        return model_classes.get(model_name, IsolationForestDetector)



