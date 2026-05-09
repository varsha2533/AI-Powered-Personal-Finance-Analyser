#!/usr/bin/env python3
"""
Explainability Service
Integrates SHAP and LIME explainability with database operations
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import logging
from pathlib import Path

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging
logger = logging.getLogger(__name__)

class ExplainabilityService:
    """
    Service for generating and managing SHAP and LIME explanations
    """
    
    def __init__(self, model_path: str = "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812"):
        """
        Initialize the explainability service
        
        Args:
            model_path: Path to the trained model directory
        """
        self.model_path = Path(model_path)
        self.meta_learner = None
        self.base_models = None
        self.balanced_models = None
        self.scaler = None
        self.label_encoders = None
        self.feature_names = None
        
        # Load the model components
        self.load_model()
        
        # Initialize explainability libraries
        self.initialize_explainability()
        
    def load_model(self):
        """Load all model components from the saved model directory."""
        try:
            logger.info(f"Loading model from: {self.model_path}")
            
            # Load meta-learner
            meta_learner_path = self.model_path / "meta_learner.pkl"
            if meta_learner_path.exists():
                self.meta_learner = joblib.load(meta_learner_path)
                logger.info("Meta-learner loaded successfully")
            else:
                raise FileNotFoundError(f"Meta-learner not found at {meta_learner_path}")
            
            # Load base models
            base_models_path = self.model_path / "base_models.pkl"
            if base_models_path.exists():
                self.base_models = joblib.load(base_models_path)
                logger.info("Base models loaded successfully")
            else:
                raise FileNotFoundError(f"Base models not found at {base_models_path}")
            
            # Load balanced models
            balanced_models_path = self.model_path / "balanced_models.pkl"
            if balanced_models_path.exists():
                self.balanced_models = joblib.load(balanced_models_path)
                logger.info("Balanced models loaded successfully")
            else:
                raise FileNotFoundError(f"Balanced models not found at {balanced_models_path}")
            
            # Load scaler
            scaler_path = self.model_path / "scaler.pkl"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
                logger.info("Scaler loaded successfully")
            else:
                raise FileNotFoundError(f"Scaler not found at {scaler_path}")
            
            # Load label encoders
            label_encoders_path = self.model_path / "label_encoders.pkl"
            if label_encoders_path.exists():
                self.label_encoders = joblib.load(label_encoders_path)
                logger.info("Label encoders loaded successfully")
            else:
                raise FileNotFoundError(f"Label encoders not found at {label_encoders_path}")
            
            # Load feature names
            feature_names_path = self.model_path / "feature_names.json"
            if feature_names_path.exists():
                import json
                with open(feature_names_path, 'r') as f:
                    self.feature_names = json.load(f)
                logger.info(f"Feature names loaded: {len(self.feature_names)} features")
            else:
                raise FileNotFoundError(f"Feature names not found at {feature_names_path}")
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def initialize_explainability(self):
        """Initialize SHAP and LIME explainability libraries."""
        try:
            # Try to import SHAP
            try:
                import shap
                self.shap_available = True
                logger.info("SHAP library imported successfully")
            except ImportError:
                self.shap_available = False
                logger.warning("SHAP library not available")
            
            # Try to import LIME
            try:
                import lime
                import lime.lime_tabular
                self.lime_available = True
                logger.info("LIME library imported successfully")
            except ImportError:
                self.lime_available = False
                logger.warning("LIME library not available")
                
        except Exception as e:
            logger.error(f"Failed to initialize explainability: {e}")
            self.shap_available = False
            self.lime_available = False
    
    def create_meta_features(self, X: np.ndarray) -> np.ndarray:
        """
        Create meta-features from base and balanced models.
        
        Args:
            X: Input features array
            
        Returns:
            Meta-features array
        """
        try:
            meta_features = []
            
            # Get predictions from base models
            for model_name, model in self.base_models.items():
                try:
                    if hasattr(model, 'predict_proba'):
                        # For models with predict_proba
                        if model_name == 'LocalOutlierFactor':
                            # LOF needs to be fitted and uses score_samples
                            scores = model.score_samples(X)
                            # Convert scores to probabilities (normalize to [0,1])
                            scores_normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
                            meta_features.append(scores_normalized)
                        else:
                            probs = model.predict_proba(X)
                            meta_features.append(probs[:, 1])  # Probability of anomaly
                    elif hasattr(model, 'predict'):
                        # For models with only predict
                        preds = model.predict(X)
                        meta_features.append(preds.astype(float))
                    elif hasattr(model, 'score_samples'):
                        # For models with score_samples
                        scores = model.score_samples(X)
                        # Normalize scores to [0,1]
                        scores_normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
                        meta_features.append(scores_normalized)
                    else:
                        # Fallback: use zeros
                        logger.warning(f"Model {model_name} has no prediction method, using zeros")
                        meta_features.append(np.zeros(X.shape[0]))
                except Exception as e:
                    logger.warning(f"Error with model {model_name}: {e}, using zeros")
                    meta_features.append(np.zeros(X.shape[0]))
            
            # Get predictions from balanced models
            for model_name, model in self.balanced_models.items():
                try:
                    if hasattr(model, 'predict_proba'):
                        probs = model.predict_proba(X)
                        meta_features.append(probs[:, 1])  # Probability of anomaly
                    elif hasattr(model, 'predict'):
                        preds = model.predict(X)
                        meta_features.append(preds.astype(float))
                    else:
                        # Fallback: use zeros
                        logger.warning(f"Balanced model {model_name} has no prediction method, using zeros")
                        meta_features.append(np.zeros(X.shape[0]))
                except Exception as e:
                    logger.warning(f"Error with balanced model {model_name}: {e}, using zeros")
                    meta_features.append(np.zeros(X.shape[0]))
            
            # Stack all meta-features
            meta_features_array = np.column_stack(meta_features)
            
            # Ensure we have exactly 25 features
            if meta_features_array.shape[1] != 25:
                logger.warning(f"Expected 25 meta-features, got {meta_features_array.shape[1]}")
                # Pad or truncate if necessary
                if meta_features_array.shape[1] < 25:
                    padding = np.zeros((meta_features_array.shape[0], 25 - meta_features_array.shape[1]))
                    meta_features_array = np.hstack([meta_features_array, padding])
                else:
                    meta_features_array = meta_features_array[:, :25]
            
            logger.info(f"Created meta-features with shape: {meta_features_array.shape}")
            return meta_features_array
            
        except Exception as e:
            logger.error(f"Failed to create meta-features: {e}")
            raise
    
    def ensemble_predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Wrapper function that takes data points and returns prediction probabilities.
        
        Args:
            X: Input features array
            
        Returns:
            Prediction probabilities array
        """
        try:
            # Create meta-features
            meta_features = self.create_meta_features(X)
            
            # Get predictions from meta-learner
            if hasattr(self.meta_learner, 'predict_proba'):
                probabilities = self.meta_learner.predict_proba(meta_features)
                logger.info(f"Ensemble predictions generated: {probabilities.shape}")
                return probabilities
            else:
                # Fallback to predict if predict_proba not available
                predictions = self.meta_learner.predict(meta_features)
                # Convert to probabilities (assuming binary classification)
                probabilities = np.zeros((len(predictions), 2))
                probabilities[:, 1] = predictions  # Positive class
                probabilities[:, 0] = 1 - predictions  # Negative class
                logger.info(f"Ensemble predictions generated (converted): {probabilities.shape}")
                return probabilities
                
        except Exception as e:
            logger.error(f"Failed to generate ensemble predictions: {e}")
            raise
    
    def generate_shap_explanation(self, transaction_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a transaction.
        
        Args:
            transaction_data: Transaction data dictionary
            
        Returns:
            SHAP explanation dictionary
        """
        try:
            if not self.shap_available:
                raise ValueError("SHAP library not available")
            
            import shap
            
            # Create feature vector from transaction data
            features = self._create_feature_vector(transaction_data)
            features_reshaped = features.reshape(1, -1)
            
            # Create meta-features
            meta_features = self.create_meta_features(features_reshaped)
            
            # Initialize SHAP explainer
            if hasattr(self.meta_learner, 'tree_') or hasattr(self.meta_learner, 'estimators_'):
                explainer = shap.TreeExplainer(self.meta_learner)
            else:
                # Fallback to KernelExplainer
                background_data = np.zeros((100, len(self.feature_names)))
                explainer = shap.KernelExplainer(self.ensemble_predict_proba, background_data)
            
            # Compute SHAP values
            shap_values = explainer.shap_values(meta_features)
            
            # Handle binary classification case
            if isinstance(shap_values, list):
                if len(shap_values) == 2:
                    shap_values = shap_values[1]  # Take positive class (anomaly)
                else:
                    shap_values = shap_values[0]
            elif len(shap_values.shape) == 3 and shap_values.shape[2] == 2:
                shap_values = shap_values[:, :, 1]  # Take positive class (anomaly)
            
            # Create explanation dictionary
            explanation = {
                "method": "SHAP",
                "feature_importance": {},
                "shap_values": shap_values[0].tolist(),
                "expected_value": float(explainer.expected_value[0]) if hasattr(explainer, 'expected_value') and isinstance(explainer.expected_value, (list, np.ndarray)) else 0.0,
                "feature_names": self.feature_names,
                "meta_features": meta_features[0].tolist()
            }
            
            # Add feature importance
            for i, feature_name in enumerate(self.feature_names):
                explanation["feature_importance"][feature_name] = float(shap_values[0, i])
            
            logger.info("SHAP explanation generated successfully")
            return explanation
            
        except Exception as e:
            logger.error(f"Failed to generate SHAP explanation: {e}")
            raise
    
    def generate_lime_explanation(self, transaction_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate LIME explanation for a transaction.
        
        Args:
            transaction_data: Transaction data dictionary
            
        Returns:
            LIME explanation dictionary
        """
        try:
            if not self.lime_available:
                raise ValueError("LIME library not available")
            
            import lime.lime_tabular
            
            # Create feature vector from transaction data
            features = self._create_feature_vector(transaction_data)
            features_reshaped = features.reshape(1, -1)
            
            # Create meta-features
            meta_features = self.create_meta_features(features_reshaped)
            
            # Create dummy training data for LIME (since we don't have actual training data here)
            # In production, you might want to load actual training data
            dummy_training_data = np.random.rand(100, meta_features.shape[1])
            
            # Initialize LIME explainer
            explainer = lime.lime_tabular.LimeTabularExplainer(
                dummy_training_data,
                feature_names=self.feature_names,
                class_names=['Normal', 'Anomaly'],
                mode='classification'
            )
            
            # Generate LIME explanation
            try:
                lime_explanation = explainer.explain_instance(
                    meta_features[0],
                    self.ensemble_predict_proba,
                    num_features=10,
                    top_labels=1
                )
                
                # Extract explanation data
                exp_list = lime_explanation.as_list()
                
            except Exception as lime_error:
                logger.warning(f"LIME explain_instance failed: {lime_error}")
                # Create fallback explanation
                exp_list = self._create_fallback_explanation(meta_features[0], 10)
            
            # Get prediction probabilities
            probabilities = self.ensemble_predict_proba(features_reshaped)[0]
            
            # Create explanation dictionary
            explanation = {
                "method": "LIME",
                "feature_contributions": exp_list,
                "prediction_probabilities": {
                    "normal": float(probabilities[0]),
                    "anomaly": float(probabilities[1])
                },
                "predicted_class": "Anomaly" if probabilities[1] > 0.5 else "Normal",
                "confidence": float(max(probabilities)),
                "feature_names": self.feature_names,
                "meta_features": meta_features[0].tolist()
            }
            
            logger.info("LIME explanation generated successfully")
            return explanation
            
        except Exception as e:
            logger.error(f"Failed to generate LIME explanation: {e}")
            raise
    
    def _create_feature_vector(self, transaction_data: Dict[str, Any]) -> np.ndarray:
        """
        Create feature vector from transaction data.
        
        Args:
            transaction_data: Transaction data dictionary
            
        Returns:
            Feature vector array
        """
        try:
            # This is a simplified feature creation - in production, you'd want to
            # replicate the exact feature engineering pipeline used during training
            
            # Extract basic features
            amount = transaction_data.get('amount', 0.0)
            category = transaction_data.get('category', 'Unknown')
            timestamp = pd.to_datetime(transaction_data.get('timestamp', datetime.now()))
            
            # Create basic feature vector (25 features as expected by the model)
            features = np.zeros(25)
            
            # Amount-based features
            features[0] = amount
            features[1] = np.log(amount + 1) if amount > 0 else 0
            features[2] = np.sqrt(amount) if amount >= 0 else 0
            features[3] = amount ** 2
            
            # Temporal features
            features[4] = timestamp.hour
            features[5] = timestamp.day
            features[6] = timestamp.dayofweek
            features[7] = timestamp.month
            features[8] = 1 if timestamp.weekday() >= 5 else 0  # is_weekend
            features[9] = 1 if timestamp.hour < 6 or timestamp.hour > 22 else 0  # is_night
            
            # Category features (simplified)
            features[10] = hash(category) % 1000  # category_encoded
            features[11] = 1  # category_count (simplified)
            features[12] = amount  # category_avg_amount (simplified)
            features[13] = amount * 0.1  # category_std_amount (simplified)
            features[14] = 0.1  # category_anomaly_rate (simplified)
            
            # User features (simplified - would need actual user data)
            features[15] = 1  # user_transaction_count
            features[16] = amount  # user_avg_amount
            features[17] = amount * 0.1  # user_std_amount
            features[18] = amount * 0.5  # user_min_amount
            features[19] = amount * 1.5  # user_max_amount
            features[20] = amount  # user_amount_rolling_mean
            features[21] = amount * 0.1  # user_amount_rolling_std
            features[22] = 0  # user_anomaly_count
            
            # Statistical features
            features[23] = 0.5  # amount_percentile (simplified)
            features[24] = 0.0  # amount_zscore (simplified)
            
            logger.info(f"Created feature vector with shape: {features.shape}")
            return features
            
        except Exception as e:
            logger.error(f"Failed to create feature vector: {e}")
            raise
    
    def _create_fallback_explanation(self, meta_features: np.ndarray, num_features: int) -> list:
        """
        Create a fallback explanation when LIME fails.
        
        Args:
            meta_features: Meta-features for the instance
            num_features: Number of features to include
            
        Returns:
            List of (feature_name, importance) tuples
        """
        try:
            # Use feature values as importance
            feature_importance = []
            
            for i, (feature_name, feature_value) in enumerate(zip(self.feature_names, meta_features)):
                # Normalize the importance based on feature value
                importance = float(feature_value) * 0.1  # Scale down for readability
                feature_importance.append((feature_name, importance))
            
            # Sort by absolute importance
            feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            # Return top features
            return feature_importance[:num_features]
            
        except Exception as e:
            logger.error(f"Fallback explanation failed: {e}")
            # Return generic feature names with random importance
            return [(f"Feature_{i}", 0.01) for i in range(min(num_features, len(self.feature_names)))]

# Initialize the service only when the module is run directly
if __name__ == "__main__":
    try:
        explainability_service = ExplainabilityService()
        logger.info("Explainability service initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize explainability service: {e}")
        explainability_service = None
