"""
Optimized Ensemble Model for Anomaly Detection
(Clean, lightweight version compatible with ml_loader.py)
"""

import os
import logging
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any

import threading
from pathlib import Path

# SHAP / LIME will be lazily imported
_shap = None
_lime = None

logger = logging.getLogger(__name__)


class OptimizedEnsembleModel:
    """
    Lightweight ensemble model wrapper.
    - DOES NOT load pickle files.
    - Files are injected by ml_loader.py before use.
    - SHAP/LIME/Gemini are lazily initialized (only when called).
    """

    def __init__(self):
        # These attributes will be injected by ml_loader.py
        self.base_models = None
        self.meta_learner = None
        self.balanced_models = None
        self.scaler = None
        self.label_encoders = None

        # metadata
        self.model_version = "unknown"
        self.optimized_threshold = 0.51

        # lazy explainability objects
        self._shap_explainer = None
        self._lime_explainer = None
        self._gemini = None

        # simple feature names (replace with real ones later)
        self.feature_names = []
        self.categorical_features = []

        logger.info("OptimizedEnsembleModel initialized (waiting for components)")

    # -------------------------------------------------------------
    # Lazy initializers
    # -------------------------------------------------------------
    def _lazy_init_shap(self):
        global _shap
        if self._shap_explainer is None:
            try:
                if _shap is None:
                    import shap as _shap_import
                    _shap = _shap_import

                self._shap_explainer = _shap.TreeExplainer(self.meta_learner)
                logger.info("SHAP explainer initialized")
            except Exception as e:
                logger.error(f"Failed to initialize SHAP: {e}")
                self._shap_explainer = None

    def _lazy_init_lime(self):
        global _lime
        if self._lime_explainer is None:
            try:
                if _lime is None:
                    import lime
                    import lime.lime_tabular
                    _lime = lime

                # Minimal dummy training data — replaced with real FA features later
                self.feature_names = [f"feature_{i}" for i in range(10)]
                training_data = np.zeros((1, len(self.feature_names)))

                self._lime_explainer = _lime.lime_tabular.LimeTabularExplainer(
                    training_data=training_data,
                    feature_names=self.feature_names,
                    class_names=["Normal", "Anomaly"],
                    categorical_features=[],
                    mode="classification"
                )
                logger.info("LIME explainer initialized")
            except Exception as e:
                logger.error(f"Failed to initialize LIME: {e}")
                self._lime_explainer = None

    def _lazy_init_gemini(self):
        if self._gemini is None:
            try:
                from google.generativeai import configure, GenerativeModel
                key = os.getenv("GEMINI_API_KEY")
                if not key:
                    logger.warning("Gemini API key missing")
                    return

                configure(api_key=key)
                self._gemini = GenerativeModel("gemini-pro")
                logger.info("Gemini NLP model initialized")

            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
                self._gemini = None

    # -------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------
    def preprocess_features(self, features: Dict[str, Any]) -> np.ndarray:
        """
        Build the feature vector used by the ensemble.
        - Creates a 25-dimensional feature vector based on feature_names.json
        - Handles missing/empty label_encoders gracefully
        - Skips scaling if scaler is not fitted
        - Never raises exceptions
        """
        try:
            # 1. Initialize feature vector with zeros
            if not hasattr(self, 'feature_names') or not self.feature_names:
                logger.warning("feature_names not initialized, using default feature names")
                feature_vector = {f"feature_{i}": 0.0 for i in range(25)}
            else:
                feature_vector = {name: 0.0 for name in self.feature_names}
            
            # 2. Process amount
            try:
                amount = features.get("amount")
                if amount is not None:
                    feature_vector["amount"] = float(amount)
            except (ValueError, TypeError) as e:
                logger.warning(f"Failed to process amount '{amount}': {e}")
            
            # 3. Process timestamp
            try:
                ts_raw = features.get("timestamp")
                if ts_raw:
                    ts = pd.to_datetime(ts_raw)
                    feature_vector.update({
                        "hour": float(ts.hour),
                        "day_of_week": float(ts.weekday()),
                        "day_of_month": float(ts.day),
                        "month": float(ts.month)
                    })
            except Exception as e:
                logger.warning(f"Failed to process timestamp '{ts_raw}': {e}")
            
            # 4. Process category (if label_encoders are available)
            try:
                category = features.get("category")
                if category and hasattr(self, 'label_encoders') and self.label_encoders:
                    le = self.label_encoders.get("category")
                    if le is not None:
                        if hasattr(le, 'transform'):
                            # For label encoded categories
                            encoded = le.transform([str(category)])[0]
                            feature_vector["category_encoded"] = float(encoded)
                        elif hasattr(le, 'classes_'):
                            # For one-hot encoded categories
                            cat_col = f'category_{category}'
                            if cat_col in feature_vector:
                                feature_vector[cat_col] = 1.0
            except Exception as e:
                logger.warning(f"Failed to encode category '{category}': {e}")
            
            # 5. Convert to numpy array in the correct order
            if hasattr(self, 'feature_names') and self.feature_names:
                X = np.array([[feature_vector.get(name, 0.0) for name in self.feature_names]], dtype=np.float32)
            else:
                X = np.array([list(feature_vector.values())], dtype=np.float32)
            
            # 6. Apply scaling if scaler is available and fitted
            if hasattr(self, 'scaler') and self.scaler is not None:
                if hasattr(self.scaler, 'mean_') and hasattr(self.scaler, 'scale_'):
                    try:
                        X = self.scaler.transform(X)
                    except Exception as e:
                        logger.warning(f"Scaling failed: {e}")
                else:
                    logger.warning("Scaler not fitted - skipping scaling")
            
            return X
            
        except Exception as e:
            logger.error(f"Error in preprocess_features: {e}")
            # Return zeros if anything goes wrong
            return np.zeros((1, len(self.feature_names) if hasattr(self, 'feature_names') else 25), dtype=np.float32)

    def _get_model_score(self, model, X):
        """Get prediction score from a model using the best available method."""
        # Try predict_proba first (preferred)
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X)[:, 1]
            
        # Fall back to decision_function
        if hasattr(model, 'decision_function'):
            scores = model.decision_function(X)
            # Scale to [0, 1] using sigmoid
            return 1 / (1 + np.exp(-scores))
            
        # Fall back to score_samples
        if hasattr(model, 'score_samples'):
            scores = model.score_samples(X)
            # Simple min-max scaling to [0, 1]
            scores = (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-10)
            return scores
            
        # Last resort: use predict if nothing else is available
        if hasattr(model, 'predict'):
            return model.predict(X).astype(float)
            
        logger.warning(f"Model {type(model).__name__} has no prediction methods available")
        return np.zeros(X.shape[0])  # Return neutral prediction

    def predict_anomaly(self, tx_features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict anomaly using ONLY the meta_learner on the 25-dim feature vector.
        We deliberately ignore base_models and balanced_models for v2, because
        the RandomForest meta_learner was trained directly on 25 features
        (see feature_names.json).
        
        Args:
            tx_features: Dictionary containing transaction data with keys:
                        - amount: float
                        - category: str (optional)
                        - timestamp: str (ISO format)
                        
        Returns:
            Dictionary with prediction results:
            - is_anomaly: bool
            - probability: float in [0, 1]
            - confidence: float in [0, 1]
            - threshold: float
            - model_version: str
            - error: str (only present if prediction failed)
        """
        # 1) Build feature vector (1, n_features)
        try:
            X = self.preprocess_features(tx_features)  # should return np.array of shape (1, n_features)
            logger.debug(f"Preprocessed feature vector shape: {X.shape}")
        except Exception as e:
            logger.error("Error in preprocess_features: %s", e, exc_info=True)
            return {
                "is_anomaly": False,
                "probability": 0.0,
                "confidence": 0.0,
                "error": f"Feature preprocessing failed: {e}",
                "model_version": getattr(self, "model_version", "unknown"),
                "threshold": getattr(self, "optimized_threshold", 0.6)
            }

        # 2) Meta-learner prediction (no ensemble stacking here)
        try:
            if not hasattr(self, 'meta_learner') or self.meta_learner is None:
                raise ValueError("meta_learner is not initialized")
                
            proba = self.meta_learner.predict_proba(X)[0, 1]  # Get probability of positive class (anomaly)
            proba = float(proba)
            
        except Exception as e:
            logger.error("Meta-learner prediction failed: %s", e, exc_info=True)
            return {
                "is_anomaly": False,
                "probability": 0.0,
                "confidence": 0.0,
                "error": f"Meta-learner prediction failed: {e}",
                "model_version": getattr(self, "model_version", "unknown"),
                "threshold": getattr(self, "optimized_threshold", 0.6)
            }

        # 3) Threshold + confidence
        threshold = getattr(self, "optimized_threshold", 0.6)
        is_anomaly = bool(proba >= threshold)
        confidence = float(abs(proba - threshold))

        return {
            "is_anomaly": is_anomaly,
            "probability": proba,
            "confidence": confidence,
            "threshold": threshold,
            "model_version": getattr(self, "model_version", "unknown"),
        }

    # -------------------------------------------------------------
    # SHAP Explanation
    # -------------------------------------------------------------
    def shap_explain(self, features: Dict[str, Any]):
        self._lazy_init_shap()
        if not self._shap_explainer:
            return {"error": "SHAP not available"}

        try:
            X = self.preprocess_features(features)
            shap_values = self._shap_explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = [v.tolist() for v in shap_values]
            else:
                shap_values = shap_values.tolist()

            return {
                "shap_values": shap_values,
                "feature_names": self.feature_names,
                "model_version": self.model_version
            }
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            return {"error": str(e), "model_version": self.model_version}

    # -------------------------------------------------------------
    # LIME Explanation
    # -------------------------------------------------------------
    def lime_explain(self, features: Dict[str, Any]):
        self._lazy_init_lime()
        if not self._lime_explainer:
            return {"error": "LIME not available"}

        try:
            X = self.preprocess_features(features)

            def pred_fn(x):
                base_preds = []
                for model in self.base_models:
                    base_preds.append(model.predict_proba(x)[:, 1])
                meta = np.column_stack(base_preds)
                return self.meta_learner.predict_proba(meta)

            exp = self._lime_explainer.explain_instance(
                X[0], pred_fn, num_features=5, top_labels=1
            )

            out = {
                "model_version": self.model_version,
                "feature_importance": []
            }

            for i, (feature, weight) in enumerate(exp.as_list(label=1)):
                out["feature_importance"].append({
                    "feature": feature,
                    "weight": float(weight),
                    "feature_index": i
                })

            return out

        except Exception as e:
            logger.error(f"LIME explanation failed: {e}")
            return {"error": str(e), "model_version": self.model_version}

    # -------------------------------------------------------------
    # NLP Explanation
    # -------------------------------------------------------------
    def nlp_explain(self, prediction, features):
        self._lazy_init_gemini()
        if not self._gemini:
            return {"explanation": "NLP not available", "model_version": self.model_version}

        try:
            text = f"""
            Transaction details: {features}
            Result: anomaly={prediction['is_anomaly']}, probability={prediction['probability']:.2f}
            Provide a concise explanation.
            """

            resp = self._gemini.generate_content(text)
            return {
                "explanation": resp.text.strip(),
                "model_version": self.model_version
            }
        except Exception as e:
            return {
                "explanation": f"NLP explanation failed: {e}",
                "model_version": self.model_version
            }