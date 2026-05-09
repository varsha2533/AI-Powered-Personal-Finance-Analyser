"""
SHAP Explanation Service for AI Personal Finance Analyzer

Provides model-agnostic SHAP explanations with resource constraints.
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union
import warnings

# Suppress SHAP warnings
warnings.filterwarnings('ignore', category=UserWarning, module='shap')

logger = logging.getLogger(__name__)

def get_fallback_explanation(features: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    Generate a fallback explanation when SHAP explanation fails.
    
    Args:
        features: Dictionary of feature names to their values
        
    Returns:
        List of dictionaries containing feature explanations with placeholders for SHAP values
    """
    explanations = []
    for i, (feature, value) in enumerate(features.items(), 1):
        explanations.append({
            'feature': feature,
            'value': float(value) if isinstance(value, (int, float, np.number)) else str(value),
            'shap_value': 0.0,  # Placeholder value
            'rank': i
        })
    return explanations

class SHAPExplainer:
    """
    Lightweight SHAP explainer with resource constraints for production use.
    
    Features:
    - Lazy initialization of SHAP explainer
    - Memory-efficient with configurable background sample size
    - Structured output for easy consumption
    - Graceful degradation on failure
    """
    
    def __init__(self, model: Any, background_sample_size: int = 100):
        """
        Initialize the SHAP explainer.
        
        Args:
            model: The trained model with a predict_proba or predict method
            background_sample_size: Number of samples to use for background distribution
        """
        self.model = model
        self.background_sample_size = background_sample_size
        self._explainer = None
        self._background_data = None
        self._feature_names = None
        logger.info("SHAPExplainer initialized with background_sample_size=%d", 
                   background_sample_size)
    
    def _initialize_explainer(self, X: Union[pd.DataFrame, np.ndarray]) -> None:
        """Lazily initialize the SHAP explainer with background data."""
        if self._explainer is not None:
            return
            
        try:
            import shap
            from shap import Explainer, TreeExplainer, KernelExplainer
            
            # Store feature names if available
            if hasattr(X, 'columns'):
                self._feature_names = list(X.columns)
                X_array = X.values
            else:
                X_array = np.array(X)
                self._feature_names = [f"feature_{i}" for i in range(X_array.shape[1])]
            
            # Sample background data
            n_samples = min(len(X_array), self.background_sample_size)
            self._background_data = X_array[np.random.choice(
                X_array.shape[0], 
                n_samples, 
                replace=False
            )]
            
            # Select appropriate explainer
            if hasattr(self.model, 'predict_proba'):
                predict_fn = self.model.predict_proba
            else:
                predict_fn = self.model.predict
            
            # Try TreeExplainer for tree-based models
            try:
                if hasattr(self.model, 'tree_') or hasattr(self.model, 'estimators_'):
                    self._explainer = TreeExplainer(
                        self.model,
                        data=self._background_data,
                        feature_perturbation="interventional"
                    )
                    logger.info("Initialized TreeExplainer")
                else:
                    # Fall back to KernelExplainer for non-tree models
                    self._explainer = KernelExplainer(
                        predict_fn,
                        self._background_data
                    )
                    logger.info("Initialized KernelExplainer")
            except Exception as e:
                logger.warning("TreeExplainer failed, falling back to KernelExplainer: %s", str(e))
                self._explainer = KernelExplainer(predict_fn, self._background_data)
                
        except ImportError:
            logger.error("SHAP not installed. Please install with: pip install shap")
            raise
        except Exception as e:
            logger.error("Failed to initialize SHAP explainer: %s", str(e))
            self._explainer = None
    
    def explain(
        self, 
        features: Union[Dict[str, float], np.ndarray, pd.DataFrame],
        return_raw: bool = False
    ) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Generate SHAP explanation for the given features.
        
        Args:
            features: Input features as dict, numpy array, or pandas DataFrame
            return_raw: If True, return raw SHAP values instead of formatted results
            
        Returns:
            List of dicts with feature explanations or raw SHAP values if return_raw=True
        """
        try:
            # Convert input to numpy array if needed
            if isinstance(features, dict):
                if not self._feature_names:
                    self._feature_names = list(features.keys())
                X = np.array([[features[f] for f in self._feature_names]])
                feature_values = [features[f] for f in self._feature_names]
            elif hasattr(features, 'iloc'):  # Handle DataFrame input
                if not self._feature_names:
                    self._feature_names = features.columns.tolist()
                X = features.values.reshape(1, -1)
                feature_values = X[0].tolist()
            else:  # Handle numpy array input
                X = np.array(features).reshape(1, -1)
                if not self._feature_names:
                    self._feature_names = [f'feature_{i}' for i in range(X.shape[1])]
                feature_values = X[0].tolist()
            
            # Lazy initialize explainer with the first call
            if self._explainer is None:
                self._initialize_explainer(X)
                if self._explainer is None:
                    raise RuntimeError("SHAP explainer initialization failed")
            
            # Get SHAP values
            shap_values = self._explainer.shap_values(X)
            
            # Handle different explainer outputs (e.g., for multi-class)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class for binary classification
            
            # Ensure we have a 2D array of SHAP values
            if len(shap_values.shape) == 3:  # For some explainers that return (samples, features, classes)
                shap_values = shap_values[0]  # Take first sample
            if len(shap_values.shape) > 1:  # If still 2D, take first (and only) sample
                shap_values = shap_values[0]
            
            if return_raw:
                return {
                    'shap_values': shap_values.tolist() if hasattr(shap_values, 'tolist') else shap_values,
                    'expected_value': float(self._explainer.expected_value[1] 
                                        if hasattr(self._explainer.expected_value, '__len__') 
                                        else self._explainer.expected_value),
                    'feature_names': self._feature_names
                }
            
            # Format results
            explanations = []
            for i, (name, value, shap_val) in enumerate(zip(
                self._feature_names, 
                feature_values,
                shap_values
            )):
                explanations.append({
                    'feature': name,
                    'value': float(value),
                    'shap_value': float(shap_val),
                    'rank': 0  # Will be updated below
                })
            
            # Sort by absolute SHAP value and add ranks
            explanations.sort(key=lambda x: abs(x['shap_value']), reverse=True)
            for i, exp in enumerate(explanations, 1):
                exp['rank'] = i
            
            return explanations
            
        except Exception as e:
            logger.error("SHAP explanation failed: %s", str(e), exc_info=True)
            if return_raw:
                return {'error': str(e)}
            return []
    
    @classmethod
    def get_fallback_explanation(
        cls, 
        features: Union[Dict[str, float], np.ndarray, pd.DataFrame]
    ) -> List[Dict[str, Any]]:
        """Generate a fallback explanation when SHAP fails."""
        if isinstance(features, dict):
            features = {k: float(v) for k, v in features.items()}
            return [
                {
                    'feature': f,
                    'value': v,
                    'shap_value': 0.0,
                    'rank': i + 1,
                    'warning': 'SHAP explanation failed - using fallback'
                }
                for i, (f, v) in enumerate(features.items())
            ]
        return []
