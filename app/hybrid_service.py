"""
Hybrid Anomaly Detection and Explainability Service

This service combines:
- Stacking Ensemble for high-precision anomaly detection
- AutoEncoder for explainability with SHAP/LIME
"""

import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Transaction, Anomaly, Explanation
from app.anomaly.utils import extract_features
# Removed direct imports of ExplainabilityService and LimeService

logger = logging.getLogger(__name__)

class HybridAnomalyService:
    """
    Hybrid service that uses Stacking Ensemble for detection and AutoEncoder for explainability
    """
    
    def __init__(self):
        self.stacking_model = None
        self.autoencoder_model = None
        self.stacking_scaler = None
        self.autoencoder_scaler = None
        self.feature_names = None
        self._explainability_service = None
        self._lime_service = None
        self._load_models()
    
    def get_explainability_service(self):
        """Get or create the explainability service instance"""
        if self._explainability_service is None:
            from app.explainability.shap_service import ExplainabilityService
            self._explainability_service = ExplainabilityService()
        return self._explainability_service

    def get_lime_service(self):
        """Get or create the LIME service instance"""
        if self._lime_service is None:
            from app.explainability.lime_service import LimeService
            self._lime_service = LimeService()
        return self._lime_service

    def _load_models(self):
        """Load both Stacking Ensemble and AutoEncoder models"""
        try:
            # Load Stacking Ensemble for detection
            logger.info("Loading Stacking Ensemble model...")
            stacking_package = joblib.load('models/ensemble/Stacking_meta_learner.joblib')
            self.stacking_model = stacking_package
            
            # Load AutoEncoder for explainability
            logger.info("Loading AutoEncoder model for explainability...")
            autoencoder_package = joblib.load('models/best_model.joblib')
            self.autoencoder_model = autoencoder_package['model']
            self.autoencoder_scaler = autoencoder_package['scaler']
            self.feature_names = autoencoder_package['feature_names']
            
            # Load base models for stacking
            self.base_models = {}
            self.base_models['IsolationForest'] = joblib.load('models/anomaly_detection/IsolationForest.pkl')['model']
            self.base_models['LOF'] = joblib.load('models/anomaly_detection/LOF.pkl')['model']
            
            try:
                from tensorflow.keras.models import load_model
                self.base_models['AutoEncoder'] = load_model('models/anomaly_detection/AutoEncoder_tf/autoencoder.keras')
            except:
                import pickle
                with open('models/anomaly_detection/AutoEncoder.pkl', 'rb') as f:
                    autoencoder_dict = pickle.load(f)
                    self.base_models['AutoEncoder'] = autoencoder_dict['model']
            
            # Load stacking configuration
            with open('models/ensemble/Stacking_config.json', 'r') as f:
                import json
                self.stacking_config = json.load(f)
            
            logger.info("✅ Hybrid service models loaded successfully")
            logger.info(f"   - Stacking Ensemble: {type(self.stacking_model).__name__}")
            logger.info(f"   - AutoEncoder: {type(self.autoencoder_model).__name__}")
            logger.info(f"   - Feature count: {len(self.feature_names)}")
            
        except Exception as e:
            logger.error(f"Failed to load hybrid models: {e}")
            raise
    
    def _prepare_features(self, transaction_data: Dict[str, Any]) -> np.ndarray:
        """Prepare features from transaction data with proper timestamp handling"""
        # Create features
        df = pd.DataFrame([transaction_data])
        
        # Ensure timestamp is properly converted to datetime
        if 'timestamp' in df.columns and df['timestamp'].dtype == 'object':
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        features = extract_features(df)
        
        # Add missing rolling features for single transaction
        if len(features.columns) < 38:
            missing_features = [
                'rolling_mean_5', 'rolling_std_5', 'rolling_percentile_75', 'amount_vs_rolling_75'
            ]
            
            for feature in missing_features:
                if feature not in features.columns:
                    # Use current amount as default for rolling features
                    features[feature] = transaction_data.get('amount', 0)
        
        return np.array(features)
    
    def _get_stacking_prediction(self, X: np.ndarray) -> Dict[str, Any]:
        """Get prediction from Stacking Ensemble"""
        try:
            # Get base model scores
            base_scores = {}
            for name, model in self.base_models.items():
                if name == 'AutoEncoder':
                    # Reconstruction error
                    reconstructed = model.predict(X)
                    score = np.mean(np.square(X - reconstructed), axis=1)
                elif name == 'IsolationForest':
                    # Negative anomaly scores
                    score = -model.score_samples(X)
                elif name == 'LOF':
                    # Negative outlier scores
                    score = -model.score_samples(X)
                else:
                    score = model.predict(X)
                
                base_scores[name] = score
            
            # Normalize scores
            normalized_scores = {}
            for name, score in base_scores.items():
                score_min, score_max = score.min(), score.max()
                if score_max > score_min:
                    normalized_scores[name] = (score - score_min) / (score_max - score_min)
                else:
                    normalized_scores[name] = np.zeros_like(score)
            
            # Create meta-features
            meta_features = np.column_stack(list(normalized_scores.values()))
            
            # Get prediction from meta-learner
            prediction_proba = self.stacking_model.predict_proba(meta_features)
            prediction = self.stacking_model.predict(meta_features)
            
            return {
                'prediction': prediction,
                'probability': prediction_proba,
                'base_scores': base_scores,
                'meta_features': meta_features
            }
            
        except Exception as e:
            logger.error(f"Stacking prediction failed: {e}")
            raise
    
    def detect_anomaly(self, transaction_data: Dict[str, Any], db: Session) -> Dict[str, Any]:
        """
        Detect anomaly using Stacking Ensemble
        
        Args:
            transaction_data: Transaction data dictionary
            db: Database session
            
        Returns:
            Dictionary with detection results
        """
        try:
            logger.info(f"Detecting anomaly for transaction: {transaction_data.get('id', 'unknown')}")
            
            # Create features
            X = self._prepare_features(transaction_data)
            
            # Get stacking prediction
            stacking_result = self._get_stacking_prediction(X)
            
            # Determine if anomaly
            is_anomaly = bool(stacking_result['prediction'][0])
            confidence = float(stacking_result['probability'][0][1])  # Probability of anomaly
            
            # Create result
            result = {
                'transaction_id': transaction_data.get('id'),
                'is_anomaly': is_anomaly,
                'confidence': confidence,
                'detection_model': 'StackingEnsemble',
                'detection_timestamp': datetime.now().isoformat(),
                'base_scores': {
                    name: float(scores[0]) for name, scores in stacking_result['base_scores'].items()
                },
                'ensemble_performance': self.stacking_config
            }
            
            # Store anomaly in database if detected
            if is_anomaly:
                anomaly_record = Anomaly(
                    transaction_id=transaction_data.get('id'),
                    anomaly_score=confidence,
                    description=f"Detected by Stacking Ensemble (confidence: {confidence:.3f})"
                )
                db.add(anomaly_record)
                db.commit()
                logger.info(f"Anomaly stored in database with ID: {anomaly_record.id}")
            
            logger.info(f"✅ Anomaly detection completed: {'ANOMALY' if is_anomaly else 'NORMAL'} (confidence: {confidence:.3f})")
            
            return result
            
        except Exception as e:
            logger.error(f"Anomaly detection failed: {e}")
            db.rollback()
            raise
    
    def explain_anomaly(self, transaction_data: Dict[str, Any], db: Session) -> Dict[str, Any]:
        """
        Generate explanations using AutoEncoder
        
        Args:
            transaction_data: Transaction data dictionary
            db: Database session
            
        Returns:
            Dictionary with explanation results
        """
        try:
            logger.info(f"Generating explanations for transaction: {transaction_data.get('id', 'unknown')}")
            
            # Create features
            X = self._prepare_features(transaction_data)
            
            # Scale features for AutoEncoder
            X_scaled = self.autoencoder_scaler.transform(X)
            
            # Generate SHAP explanation
            shap_result = self.explainability_service.generate_shap_global_explanation(
                self.autoencoder_model, X_scaled, self.feature_names
            )
            
            # Generate LIME explanation
            lime_result = self.lime_service.generate_lime_explanation(
                self.autoencoder_model, X_scaled, instance_index=0, 
                feature_names=self.feature_names, class_names=['Normal', 'Anomaly']
            )
            
            # Store explanations in database
            explanations = []
            
            if shap_result["status"] in ["success", "success_with_fallback"]:
                shap_explanation = Explanation(
                    transaction_id=transaction_data.get('id'),
                    method="SHAP",
                    explanation_data={
                        "plot_file": shap_result.get("file"),
                        "explanation_data": shap_result.get("shap_values_shape"),
                        "feature_count": shap_result.get("feature_count"),
                        "status": shap_result["status"]
                    }
                )
                db.add(shap_explanation)
                explanations.append(shap_explanation)
            
            if lime_result["status"] in ["success", "success_with_fallback"]:
                lime_explanation = Explanation(
                    transaction_id=transaction_data.get('id'),
                    method="LIME",
                    explanation_data={
                        "plot_file": lime_result.get("plot_file"),
                        "explanation_data": lime_result.get("explanation_data"),
                        "feature_names": lime_result.get("feature_names"),
                        "status": lime_result["status"],
                        "is_fallback": lime_result.get("is_fallback", False)
                    }
                )
                db.add(lime_explanation)
                explanations.append(lime_explanation)
            
            db.commit()
            
            # Create result
            result = {
                'transaction_id': transaction_data.get('id'),
                'explanation_model': 'AutoEncoder',
                'explanation_timestamp': datetime.now().isoformat(),
                'shap_explanation': {
                    'status': shap_result["status"],
                    'file': shap_result.get("file"),
                    'explanation_id': explanations[0].id if len(explanations) > 0 else None
                },
                'lime_explanation': {
                    'status': lime_result["status"],
                    'file': lime_result.get("plot_file"),
                    'explanation_id': explanations[1].id if len(explanations) > 1 else None
                }
            }
            
            logger.info(f"✅ Explanations generated successfully")
            logger.info(f"   - SHAP: {shap_result['status']}")
            logger.info(f"   - LIME: {lime_result['status']}")
            
            return result
            
        except Exception as e:
            logger.error(f"Explanation generation failed: {e}")
            db.rollback()
            raise
    
    def process_transaction(self, transaction_data: Dict[str, Any], db: Session) -> Dict[str, Any]:
        """
        Complete transaction processing: detection + explanation
        
        Args:
            transaction_data: Transaction data dictionary
            db: Database session
            
        Returns:
            Dictionary with complete results
        """
        try:
            logger.info(f"Processing transaction: {transaction_data.get('id', 'unknown')}")
            
            # Step 1: Detect anomaly using Stacking Ensemble
            detection_result = self.detect_anomaly(transaction_data, db)
            
            # Step 2: Generate explanations using AutoEncoder
            explanation_result = self.explain_anomaly(transaction_data, db)
            
            # Combine results
            result = {
                'transaction_id': transaction_data.get('id'),
                'processing_timestamp': datetime.now().isoformat(),
                'detection': detection_result,
                'explanation': explanation_result,
                'hybrid_setup': {
                    'detection_model': 'StackingEnsemble',
                    'explanation_model': 'AutoEncoder',
                    'detection_performance': self.stacking_config
                }
            }
            
            logger.info(f"✅ Transaction processing completed successfully")
            logger.info(f"   - Detection: {'ANOMALY' if detection_result['is_anomaly'] else 'NORMAL'}")
            logger.info(f"   - Explanations: SHAP + LIME generated")
            
            return result
            
        except Exception as e:
            logger.error(f"Transaction processing failed: {e}")
            raise

# Global instance with lazy loading
def get_hybrid_service() -> 'HybridAnomalyService':
    """Get or create the hybrid service instance with lazy loading"""
    return HybridAnomalyService()
