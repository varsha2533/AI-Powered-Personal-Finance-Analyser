from pathlib import Path
import json
import logging
from typing import Optional, Dict, Any, List, Union
import joblib
import numpy as np
import pandas as pd

# Import the ensemble model class
from app.ml.models import RF_XGB_Ensemble

logger = logging.getLogger(__name__)

class SimpleAnomalyModel:
    def __init__(self, model_dir: Optional[str] = None, force_anomaly_for_testing: bool = False):
        """Initialize the SimpleAnomalyModel with model artifacts.
        
        Args:
            model_dir: Directory containing model artifacts. If None, uses default location.
            force_anomaly_for_testing: If True, treats transactions as anomalies if probability >= force_threshold.
        """
        # Testing mode settings
        self.force_anomaly_for_testing = force_anomaly_for_testing
        self.force_threshold = 0.40  # Hardcoded threshold for testing
        # Resolve model directory
        base_dir = Path(__file__).resolve().parent.parent.parent
        default_dir = base_dir / "models" / "simple_model_v1"
        self.model_dir = Path(model_dir) if model_dir is not None else default_dir
        
        try:
            # Load model artifacts
            self.model = joblib.load(self.model_dir / "simple_model.pkl")
            self.scaler = joblib.load(self.model_dir / "simple_scaler.pkl")
            
            with open(self.model_dir / "feature_names.json") as f:
                self.feature_names = json.load(f)
                
            with open(self.model_dir / "category_levels.json") as f:
                self.categories = json.load(f)
                
            with open(self.model_dir / "config.json") as f:
                self.config = json.load(f)
            
            # Set version and threshold
            self.version = self.config.get("version", "simple_model_v1")
            
            # Determine optimal threshold
            t_from_metrics = self.config.get("metrics_test", {}).get("best_threshold")
            t_from_root = self.config.get("best_threshold")
            if t_from_metrics is not None:
                self.optimized_threshold = float(t_from_metrics)
            elif t_from_root is not None:
                self.optimized_threshold = float(t_from_root)
            else:
                self.optimized_threshold = 0.75
            
            # Determine model directory path (if not already set)
            if model_dir is None:
                model_dir_path = Path(__file__).parent.parent.parent / "models" / "simple_model_v1"
            else:
                model_dir_path = Path(model_dir)

            # Ensure we keep a reference for later
            self.model_dir_path = model_dir_path

            # ==============================
            # Initialize SHAP TreeExplainer
            # ==============================
            self.shap_explainer = None
            self.shap_enabled = False

            background_path = model_dir_path / "background_sample.npy"
            if background_path.exists():
                try:
                    import shap
                    background = np.load(background_path)
                    logger.info(
                        f"Loaded SHAP background sample from {background_path} "
                        f"with shape {background.shape}"
                    )

                    # If this is an RF+XGB ensemble, prefer the RF part for SHAP;
                    # otherwise just use the model itself.
                    base_model = getattr(self.model, "rf_model", self.model)

                    self.shap_explainer = shap.TreeExplainer(base_model, background)
                    self.shap_enabled = True
                    logger.info("Initialized SHAP TreeExplainer for simple_model_v1")
                except Exception as e:
                    logger.error(f"Failed to initialize SHAP explainer: {e}")
            else:
                logger.warning(
                    f"No SHAP background sample found at {background_path}; "
                    "SHAP explanations will be disabled."
                )
            # ==============================
            
            # Log initialization details
            logger.info(f"Initialized {self.version} from {self.model_dir.absolute()}")
            logger.info(f"Feature names ({len(self.feature_names)}): {self.feature_names}")
            logger.info(f"Categories: {self.categories}")
            logger.info(f"Using threshold: {self.optimized_threshold}")
            logger.info(f"SHAP explainer enabled: {self.shap_enabled}")
            
        except Exception as e:
            logger.error(f"Failed to initialize SimpleAnomalyModel from {self.model_dir}", exc_info=True)
            raise
    
    def preprocess_features(self, tx: Dict[str, Any]) -> np.ndarray:
        """Preprocess transaction features for model prediction.
        
        Args:
            tx: Dictionary containing transaction data with 'amount', 'category', and 'timestamp'.
                
        Returns:
            np.ndarray: Scaled feature vector ready for prediction.
        """
        try:
            # Process amount
            raw_amount = tx.get("amount", 0.0)
            try:
                amount = float(raw_amount)
            except (ValueError, TypeError):
                logger.warning(f"Invalid amount {raw_amount!r}, defaulting to 0.0")
                amount = 0.0
            
            # Process timestamp
            try:
                timestamp = pd.to_datetime(tx.get("timestamp"))
                if pd.isna(timestamp):
                    raise ValueError("Invalid timestamp")
            except Exception:
                logger.warning(f"Invalid timestamp {tx.get('timestamp')}, defaulting to 2025-01-01")
                timestamp = pd.Timestamp("2025-01-01T00:00:00")
            
            # Process category
            category = str(tx.get("category", "")).strip()
            
            # Feature engineering
            features = {
                "amount": amount,
                "log_amount": np.log1p(amount),
                "amount_squared": amount ** 2,
                "amount_cubed": amount ** 3,
                "hour": timestamp.hour,
                "day_of_week": timestamp.dayofweek,
                "is_weekend": 1 if timestamp.dayofweek in {5, 6} else 0,
                "day_of_month": timestamp.day,
                "month": timestamp.month,
            }
            
            # Add one-hot encoded categories
            for cat in self.categories:
                features[cat] = 1 if category == cat else 0
            
            # Create feature vector in correct order
            row = [float(features.get(name, 0.0)) for name in self.feature_names]
            X = np.array(row, dtype=float).reshape(1, -1)
            
            # Scale features
            try:
                return self.scaler.transform(X)
            except Exception as e:
                logger.error("Feature scaling failed, using unscaled features", exc_info=True)
                return X
                
        except Exception as e:
            logger.error("Feature preprocessing failed", exc_info=True)
            # Return zero vector with correct shape as fallback
            return np.zeros((1, len(self.feature_names)))
    
    def predict_anomaly(self, tx: Dict[str, Any]) -> Dict[str, Any]:
        """Predict if a transaction is anomalous.
        
        Args:
            tx: Dictionary containing transaction data.
                
        Returns:
            Dictionary containing prediction results and metadata.
        """
        try:
            X = self.preprocess_features(tx)
            
            # Get probability of being anomalous (class 1)
            proba = float(self.model.predict_proba(X)[0, 1])
            
            # Determine if this is an anomaly based on the current mode
            if self.force_anomaly_for_testing:
                is_anomaly = bool(proba >= self.force_threshold)
                if is_anomaly:
                    logger.info(f"[FORCE-ANOMALY] Enabled — using threshold {self.force_threshold} for testing")
            else:
                is_anomaly = bool(proba >= self.optimized_threshold)
                
            confidence = float(abs(proba - self.optimized_threshold))
            
            return {
                "is_anomaly": is_anomaly,
                "probability": proba,
                "confidence": confidence,
                "threshold": float(self.optimized_threshold),
                "model_version": self.version,
                "error": None,
            }
            
        except Exception as e:
            logger.error("Anomaly prediction failed", exc_info=True)
            return {
                "is_anomaly": False,
                "probability": 0.0,
                "confidence": 0.0,
                "threshold": float(self.optimized_threshold),
                "model_version": self.version,
                "error": str(e),
            }
            
    def explain_with_shap(self, feature_vector: Union[np.ndarray, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate a SHAP-based explanation for a single transaction.

        Parameters
        ----------
        feature_vector : Union[np.ndarray, Dict[str, Any]]
            1D array of features for a single transaction (already preprocessed)
            or a transaction dictionary with 'amount', 'category', 'timestamp'.

        Returns
        -------
        Dict[str, Any]
            Explanation payload with top features and SHAP values, or an error.
        """
        if not self.shap_enabled or self.shap_explainer is None:
            return {
                "type": "shap_error",
                "error": "SHAP explainer is not initialized",
            }

        try:
            # Handle both dict and array inputs
            if isinstance(feature_vector, dict):
                # Preprocess the transaction if a dict is provided
                x = self.preprocess_features(feature_vector)
            else:
                # Ensure shape (1, n_features) for array inputs
                x = np.asarray(feature_vector, dtype=float).reshape(1, -1)

            # Compute SHAP values
            shap_values = self.shap_explainer.shap_values(x)

            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                # binary classification → use positive class (1) if available
                if len(shap_values) == 1:
                    sv = shap_values[0]
                else:
                    sv = shap_values[1]  # Use positive class (1) for binary classification
            else:
                sv = shap_values

            # Convert to numpy array and ensure 1D
            sv = np.array(sv)
            
            # Handle different possible shapes
            if sv.ndim > 1:
                shap_for_pos = sv[0]  # Take first (and only) sample
            else:
                shap_for_pos = sv
                
            # Ensure it's 1D
            shap_for_pos = shap_for_pos.ravel()
            
            # Get absolute values for sorting
            abs_shap = np.abs(shap_for_pos)
            
            # Get top K features
            top_k = min(5, len(abs_shap))
            top_indices = np.argsort(-abs_shap)[:top_k]

            # Prepare feature importance results
            top_features = []
            for idx in top_indices:
                # Safely get feature name
                if self.feature_names is not None and len(self.feature_names) > 0 and idx < len(self.feature_names):
                    name = self.feature_names[idx]
                else:
                    name = f"feature_{idx}"
                
                # Safely get SHAP value (already 1D and scalar-like)
                shap_val = shap_for_pos[idx]
                abs_val = abs_shap[idx]
                
                # Convert to Python float (should be safe now)
                try:
                    shap_float = float(shap_val)
                    abs_float = float(abs_val)
                except (TypeError, ValueError):
                    # Fallback in case of unexpected types
                    shap_float = float(np.ravel(shap_val)[0]) if hasattr(shap_val, '__len__') else 0.0
                    abs_float = float(np.ravel(abs_val)[0]) if hasattr(abs_val, '__len__') else 0.0
                
                top_features.append({
                    'name': name,
                    'shap_value': shap_float,
                    'abs_shap_value': abs_float
                })

            return {
                'type': 'shap',
                'model_version': getattr(self, 'version', 'simple_model_v1'),
                'threshold': float(getattr(self, 'optimized_threshold', 0.5)) if getattr(self, 'optimized_threshold', None) is not None else None,
                'top_features': top_features,
                'raw_shap_values': shap_for_pos.tolist()
            }

        except Exception as e:
            logger.error("SHAP explanation failed in SimpleAnomalyModel", exc_info=True)
            return {
                "type": "shap_error",
                "error_type": "shap_error",
                "message": str(e),
            }
            
    def explain_instance(self, X_scaled: np.ndarray) -> dict:
        """
        Return a simple per-instance explanation based on:
        - feature_importances_ (global)
        - actual feature values for this transaction

        This is a SHAP-like proxy: we weigh the raw feature value by global importance.
        """
        model = self.model

        # 1) Get feature importances (RF/XGB/ensemble)
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            # fallback: uniform
            importances = np.ones(len(self.feature_names)) / len(self.feature_names)

        # 2) Get the actual feature vector (1, n_features)
        x = X_scaled[0]

        # 3) Compute simple "contributions" = |value * importance|
        contributions = np.abs(x * importances)

        # 4) Normalize to sum 1
        total = contributions.sum() or 1.0
        normalized = contributions / total

        feature_contribs = []
        for name, score in zip(self.feature_names, normalized):
            feature_contribs.append({
                "name": name,
                "contribution": float(score)
            })

        # Sort descending and keep top 5
        feature_contribs = sorted(
            feature_contribs,
            key=lambda d: d["contribution"],
            reverse=True
        )[:5]

        return {
            "type": "shap_like",
            "top_features": feature_contribs,
        }
