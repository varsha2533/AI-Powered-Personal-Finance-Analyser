"""
SHAP-based explanation generator for the anomaly detection model.
"""

import logging
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def compute_shap_explanation(ensemble_model: Pipeline, X_row: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute SHAP-based feature importance explanations for a single prediction.

    Implementation notes:
    - Works with a sklearn Pipeline where the last step is the estimator.
    - Uses the pipeline's preprocessing steps to transform X_row into a purely
      numeric feature space before running SHAP.
    - Returns a dict with 'top_features' and 'raw_shap_values' that matches the
      format used by the rest of the app.
    """
    try:
        logger.info("[SHAP] Starting SHAP computation for a single transaction (1-row input)")

        # Make sure we always have a 1-row DataFrame
        if not isinstance(X_row, pd.DataFrame):
            X_row = pd.DataFrame([X_row])

        # Handle both Pipeline and plain estimator cases
        if isinstance(ensemble_model, Pipeline):
            # All steps except the last are preprocessing
            preprocessor: Pipeline = ensemble_model[:-1]
            final_estimator = ensemble_model.steps[-1][1]
        else:
            # No preprocessing Pipeline – SHAP on raw numeric data only
            preprocessor = None
            final_estimator = ensemble_model

        # Transform into numeric feature space
        if preprocessor is not None:
            X_trans = preprocessor.transform(X_row)
        else:
            X_trans = X_row

        # Ensure dense numeric array
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()
        X_trans = np.asarray(X_trans)

        # Background data for KernelExplainer – for now, just reuse this row
        X_background = X_trans

        # Prediction function for SHAP (probability of class 1 = anomaly)
        def predict_proba_numeric(data: np.ndarray) -> np.ndarray:
            preds = final_estimator.predict_proba(data)
            # Return the anomaly probability
            return preds[:, 1]

        # Use KernelExplainer explicitly to avoid the Exact/Tabular path
        logger.info("[SHAP] Initializing KernelExplainer...")
        explainer = shap.KernelExplainer(predict_proba_numeric, X_background)

        logger.info("[SHAP] Computing SHAP values...")
        shap_vals = explainer.shap_values(X_trans, nsamples="auto")

        # KernelExplainer for binary classification returns a 1D array
        shap_vals = np.array(shap_vals)
        if shap_vals.ndim == 1:
            shap_for_row = shap_vals
        else:
            shap_for_row = shap_vals[0]

        # Try to get human-friendly feature names
        feature_names: List[str]
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            try:
                feature_names = list(preprocessor.get_feature_names_out())
            except Exception:
                feature_names = [f"feature_{i}" for i in range(X_trans.shape[1])]
        else:
            feature_names = [f"feature_{i}" for i in range(X_trans.shape[1])]

        abs_vals = np.abs(shap_for_row)
        order = np.argsort(abs_vals)[::-1]
        top_k = min(5, len(order))

        top_features: List[Dict[str, Any]] = []
        for idx in order[:top_k]:
            top_features.append(
                {
                    "feature": feature_names[idx],
                    "value": float(X_trans[0, idx]),
                    "importance": float(abs_vals[idx]),
                    "direction": "risk_increase" if shap_for_row[idx] > 0 else "risk_decrease",
                }
            )

        raw_shap_values: List[Dict[str, Any]] = [
            {
                "feature": feature_names[i],
                "shap_value": float(shap_for_row[i]),
                "abs_shap_value": float(abs_vals[i]),
            }
            for i in range(len(feature_names))
        ]

        logger.info("[SHAP] Successfully computed SHAP values for the transaction")

        return {
            "type": "shap_feature_importance",
            "model_version": "ensemble_model_v1",
            "top_features": top_features,
            "raw_shap_values": raw_shap_values,
            "error": None,
        }

    except Exception as e:
        logger.error("[SHAP] Error computing SHAP explanation: %s", e, exc_info=True)
        return {
            "type": "shap_feature_importance",
            "model_version": "ensemble_model_v1",
            "top_features": [],
            "raw_shap_values": [],
            "error": str(e),
        }