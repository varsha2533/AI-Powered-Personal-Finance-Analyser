"""
Shared model classes for the anomaly detection system.
"""
import numpy as np
from typing import Any, List, Optional, Tuple, Union

class RF_XGB_Ensemble:
    """
    A simple ensemble model that combines predictions from a RandomForest and XGBoost model.
    """
    def __init__(self, rf_model, xgb_model, weights=(0.5, 0.5)):
        self.rf_model = rf_model
        self.xgb_model = xgb_model
        self.weights = weights
        self.classes_ = np.array([0, 1])  # For compatibility with scikit-learn

        # Try to build a combined feature_importances_ for explainability
        rf_imp = getattr(rf_model, "feature_importances_", None)
        xgb_imp = getattr(xgb_model, "feature_importances_", None)

        if rf_imp is not None and xgb_imp is not None and len(rf_imp) == len(xgb_imp):
            # simple average of importances
            self.feature_importances_ = (rf_imp + xgb_imp) / 2.0
        elif rf_imp is not None:
            self.feature_importances_ = rf_imp
        elif xgb_imp is not None:
            self.feature_importances_ = xgb_imp
        else:
            # Fallback: uniform importances (same shape as RF feature count if possible)
            try:
                n_features = rf_model.n_features_in_
            except Exception:
                try:
                    n_features = xgb_model.n_features_in_
                except Exception:
                    n_features = 1
            self.feature_importances_ = np.ones(n_features) / float(n_features)

    def predict_proba(self, X):
        rf_proba = self.rf_model.predict_proba(X)
        xgb_proba = self.xgb_model.predict_proba(X)
        return self.weights[0] * rf_proba + self.weights[1] * xgb_proba

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
