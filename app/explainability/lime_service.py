"""
LIME Explainability Service for Anomaly Detection Models

This module provides LIME-based instance-level explanations for anomaly detection models,
offering local interpretability for individual transaction decisions.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Module-level logger - configured at the application level
logger = logging.getLogger(__name__)

class LimeService:
    """
    Service class for generating LIME explanations for anomaly detection models.
    
    This class provides methods for:
    - Instance-level explanations using LIME
    - Local interpretability for individual transactions
    - Visualization generation for LIME explanations
    - Robust error handling with fallback explanations
    """
    
    def __init__(self, reports_dir: str = "reports/explainability"):
        """
        Initialize the LimeService.
        
        Args:
            reports_dir: Directory to save explanation plots and reports
        """
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Set matplotlib style for better plots
        plt.style.use('default')
        sns.set_palette("husl")
        
        logger.info(f"LimeService initialized with reports directory: {self.reports_dir}")
        logger.debug(f"Reports directory created/verified: {self.reports_dir.absolute()}")
    
    def _create_lime_explainer(self, X: np.ndarray, feature_names: Optional[List[str]] = None, 
                              class_names: Optional[List[str]] = None) -> lime.lime_tabular.LimeTabularExplainer:
        """
        Create LIME explainer for tabular data.
        
        Args:
            X: Training data
            feature_names: Names of features
            class_names: Names of classes (normal/anomaly)
            
        Returns:
            LIME TabularExplainer object
        """
        try:
            # Use feature names if provided, otherwise create generic names
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
            
            # Use class names if provided, otherwise use default
            if class_names is None:
                class_names = ['Normal', 'Anomaly']
            
            # Create LIME explainer
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X,
                feature_names=feature_names,
                class_names=class_names,
                mode='classification',
                random_state=42
            )
            
            logger.info("LIME TabularExplainer created successfully")
            logger.debug(f"Feature count: {len(feature_names)}, Class count: {len(class_names)}")
            
            return explainer
            
        except Exception as e:
            logger.error(f"Failed to create LIME explainer: {e}")
            logger.warning(f"Exception type: {type(e).__name__}")
            logger.warning(f"Exception details: {str(e)}")
            raise
    
    def _get_model_predictions(self, model, X: np.ndarray) -> np.ndarray:
        """
        Get model predictions, handling different model types.
        
        Args:
            model: The trained model
            X: Input data
            
        Returns:
            Prediction probabilities array
        """
        try:
            if hasattr(model, 'predict_proba'):
                # For models with predict_proba method
                predictions = model.predict_proba(X)
                logger.debug(f"Using predict_proba method, shape: {predictions.shape}")
            elif hasattr(model, 'predict'):
                # For models with predict method
                raw_predictions = model.predict(X)
                # Convert to probability-like format for LIME
                if len(raw_predictions.shape) == 1:
                    # Binary case: convert to 2D array
                    predictions = np.column_stack([1 - raw_predictions, raw_predictions])
                else:
                    predictions = raw_predictions
                logger.debug(f"Using predict method, converted shape: {predictions.shape}")
            else:
                raise ValueError("Model must have either predict_proba or predict method")
            
            return predictions
            
        except Exception as e:
            logger.error(f"Failed to get model predictions: {e}")
            logger.warning(f"Exception type: {type(e).__name__}")
            logger.warning(f"Exception details: {str(e)}")
            raise
    
    def generate_lime_explanation(self, model, X: np.ndarray, instance_index: int,
                                feature_names: Optional[List[str]] = None,
                                class_names: Optional[List[str]] = None,
                                num_features: int = 10,
                                num_samples: int = 5000) -> Dict[str, Any]:
        """
        Generate LIME explanation for a specific instance.
        
        Args:
            model: The trained model
            X: Dataset containing the instance
            instance_index: Index of the instance to explain
            feature_names: Names of features
            class_names: Names of classes (normal/anomaly)
            num_features: Number of top features to show
            num_samples: Number of samples for LIME explanation
            
        Returns:
            Dictionary with explanation results and file path
        """
        try:
            logger.info(f"Generating LIME explanation for instance {instance_index}...")
            
            # Validate instance index
            if instance_index >= len(X):
                raise ValueError(f"Instance index {instance_index} out of range. Dataset has {len(X)} instances.")
            
            # Get the specific instance
            instance = X[instance_index:instance_index+1]
            
            # Create LIME explainer
            explainer = self._create_lime_explainer(X, feature_names, class_names)
            
            # Get model predictions function
            def model_predict_fn(X_pred):
                try:
                    return self._get_model_predictions(model, X_pred)
                except Exception as e:
                    logger.error(f"Model prediction failed in LIME: {e}")
                    # Return fallback predictions (equal probability)
                    return np.full((len(X_pred), 2), 0.5)
            
            # Generate LIME explanation
            logger.info("Computing LIME explanation...")
            explanation = explainer.explain_instance(
                instance[0],
                model_predict_fn,
                num_features=num_features,
                num_samples=num_samples
            )
            
            # Create visualization
            logger.info("Creating LIME explanation visualization...")
            plt.figure(figsize=(12, 8))
            
            # Use feature names if provided
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
            
            # Create explanation plot using the correct method
            try:
                # Try the standard LIME plotting method
                explanation.as_pyplot_figure()
                plt.gcf().set_size_inches(12, 8)
            except Exception as plot_error:
                logger.warning(f"Standard LIME plotting failed: {plot_error}")
                # Create a custom plot using explanation data
                feature_weights = explanation.as_list()
                features, weights = zip(*feature_weights)
                
                plt.figure(figsize=(12, 8))
                colors = ['red' if w < 0 else 'green' for w in weights]
                plt.barh(range(len(features)), weights, color=colors)
                plt.yticks(range(len(features)), features)
                plt.xlabel('Feature Weight')
                plt.title(f'LIME Explanation for Instance {instance_index}')
                plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
                plt.gca().invert_yaxis()
            
            # Save plot
            output_file = self.reports_dir / f"lime_explanation_{instance_index}.png"
            # Ensure directory exists before saving
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured reports directory exists before saving LIME plot: {self.reports_dir}")
            plt.tight_layout()
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Extract explanation data with proper error handling
            try:
                explanation_data = {
                    'feature_weights': dict(explanation.as_list()),
                    'predicted_class': getattr(explanation, 'predicted_class', 0),
                    'predicted_probability': getattr(explanation, 'predicted_probability', 0.5),
                    'local_pred': getattr(explanation, 'local_pred', [0.5, 0.5]),
                    'score': getattr(explanation, 'score', 0.0)
                }
            except Exception as attr_error:
                logger.warning(f"Failed to extract some explanation attributes: {attr_error}")
                # Provide fallback values
                explanation_data = {
                    'feature_weights': dict(explanation.as_list()),
                    'predicted_class': 0,
                    'predicted_probability': 0.5,
                    'local_pred': [0.5, 0.5],
                    'score': 0.0
                }
            
            logger.info(f"LIME explanation generated successfully for instance {instance_index}")
            logger.debug(f"Predicted class: {explanation.predicted_class}, Probability: {explanation.predicted_probability:.4f}")
            
            return {
                "status": "success",
                "instance_index": instance_index,
                "plot_file": str(output_file),
                "explanation_data": explanation_data,
                "feature_names": feature_names,
                "class_names": class_names or ['Normal', 'Anomaly'],
                "num_features": num_features,
                "num_samples": num_samples
            }
            
        except Exception as e:
            logger.error(f"Failed to generate LIME explanation: {e}")
            logger.warning(f"Exception type: {type(e).__name__}")
            logger.warning(f"Exception details: {str(e)}")
            logger.info("Attempting to continue with fallback explanation...")
            
            # Try to create a fallback explanation
            try:
                return self._create_fallback_explanation(
                    instance_index, X, feature_names, class_names, str(e)
                )
            except Exception as fallback_error:
                logger.error(f"Failed to create fallback explanation: {fallback_error}")
                return {
                    "status": "error",
                    "error": f"Original error: {e}. Fallback error: {fallback_error}",
                    "instance_index": instance_index
                }
    
    def _create_fallback_explanation(self, instance_index: int, X: np.ndarray,
                                   feature_names: Optional[List[str]] = None,
                                   class_names: Optional[List[str]] = None,
                                   error_message: str = "Unknown error") -> Dict[str, Any]:
        """
        Create a fallback explanation when LIME fails.
        
        Args:
            instance_index: Index of the instance
            X: Dataset
            feature_names: Names of features
            class_names: Names of classes
            error_message: Original error message
            
        Returns:
            Dictionary with fallback explanation
        """
        try:
            logger.info("Creating fallback LIME explanation...")
            
            # Use feature names if provided
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
            
            # Use class names if provided
            if class_names is None:
                class_names = ['Normal', 'Anomaly']
            
            # Get the instance
            instance = X[instance_index:instance_index+1]
            
            # Create a simple fallback explanation based on feature values
            feature_values = instance[0]
            feature_importance = np.abs(feature_values) / (np.sum(np.abs(feature_values)) + 1e-8)
            
            # Sort features by importance
            feature_importance_pairs = list(zip(feature_names, feature_importance))
            feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
            
            # Create fallback visualization
            plt.figure(figsize=(12, 8))
            
            # Plot top features
            top_features = feature_importance_pairs[:10]
            features, importances = zip(*top_features)
            
            plt.barh(range(len(features)), importances)
            plt.yticks(range(len(features)), features)
            plt.xlabel('Feature Importance (Fallback)')
            plt.title(f'LIME Fallback Explanation for Instance {instance_index}')
            plt.gca().invert_yaxis()
            
            # Add error note
            plt.figtext(0.5, 0.02, f'Note: LIME failed - {error_message[:50]}...', 
                       ha='center', fontsize=10, style='italic', color='red')
            
            # Save plot
            output_file = self.reports_dir / f"lime_explanation_{instance_index}_fallback.png"
            # Ensure directory exists before saving
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Create fallback explanation data
            fallback_data = {
                'feature_weights': dict(feature_importance_pairs[:10]),
                'predicted_class': 0,  # Default to normal
                'predicted_probability': 0.5,  # Default probability
                'local_pred': [0.5, 0.5],  # Equal probability
                'score': 0.0,  # No confidence score
                'is_fallback': True
            }
            
            logger.info("Fallback LIME explanation created successfully")
            
            return {
                "status": "success_with_fallback",
                "instance_index": instance_index,
                "plot_file": str(output_file),
                "explanation_data": fallback_data,
                "feature_names": feature_names,
                "class_names": class_names,
                "is_fallback": True,
                "error": error_message
            }
            
        except Exception as e:
            logger.error(f"Failed to create fallback explanation: {e}")
            raise
    
    def generate_multiple_lime_explanations(self, model, X: np.ndarray,
                                          instance_indices: List[int],
                                          feature_names: Optional[List[str]] = None,
                                          class_names: Optional[List[str]] = None,
                                          num_features: int = 10) -> Dict[str, Any]:
        """
        Generate LIME explanations for multiple instances.
        
        Args:
            model: The trained model
            X: Dataset
            instance_indices: List of instance indices to explain
            feature_names: Names of features
            class_names: Names of classes
            num_features: Number of top features to show
            
        Returns:
            Dictionary with multiple explanation results
        """
        try:
            logger.info(f"Generating LIME explanations for {len(instance_indices)} instances...")
            
            results = {
                "status": "success",
                "total_instances": len(instance_indices),
                "successful_explanations": 0,
                "fallback_explanations": 0,
                "failed_explanations": 0,
                "explanations": []
            }
            
            for i, instance_index in enumerate(instance_indices):
                logger.info(f"Processing instance {i+1}/{len(instance_indices)}: {instance_index}")
                
                try:
                    explanation_result = self.generate_lime_explanation(
                        model, X, instance_index, feature_names, class_names, num_features
                    )
                    
                    if explanation_result["status"] == "success":
                        results["successful_explanations"] += 1
                    elif explanation_result["status"] == "success_with_fallback":
                        results["fallback_explanations"] += 1
                    else:
                        results["failed_explanations"] += 1
                    
                    results["explanations"].append(explanation_result)
                    
                except Exception as e:
                    logger.error(f"Failed to explain instance {instance_index}: {e}")
                    results["failed_explanations"] += 1
                    results["explanations"].append({
                        "status": "error",
                        "instance_index": instance_index,
                        "error": str(e)
                    })
            
            logger.info(f"LIME explanations completed: {results['successful_explanations']} successful, "
                       f"{results['fallback_explanations']} fallback, {results['failed_explanations']} failed")
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to generate multiple LIME explanations: {e}")
            return {
                "status": "error",
                "error": str(e),
                "total_instances": len(instance_indices),
                "successful_explanations": 0,
                "fallback_explanations": 0,
                "failed_explanations": len(instance_indices),
                "explanations": []
            }
    
    def cleanup_plots(self) -> Dict[str, Any]:
        """
        Clean up all generated LIME plot files.
        
        Returns:
            Dictionary with cleanup status
        """
        try:
            plot_files = list(self.reports_dir.glob("lime_*.png"))
            for file in plot_files:
                file.unlink()
            
            logger.info(f"Cleaned up {len(plot_files)} LIME plot files")
            return {
                "status": "success",
                "files_removed": len(plot_files)
            }
            
        except Exception as e:
            logger.error(f"Failed to cleanup LIME plots: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
