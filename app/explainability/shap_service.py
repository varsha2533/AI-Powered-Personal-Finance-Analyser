"""
SHAP Explainability Service for Anomaly Detection Models

This module provides SHAP-based explanations for anomaly detection models
including global feature importance and local instance explanations.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from shap import Explainer, TreeExplainer

# Module-level logger - configured at the application level
logger = logging.getLogger(__name__)


class ExplainabilityService:
    """
    Service class for generating SHAP explanations for anomaly detection models.
    
    This class provides methods for:
    - Global feature importance analysis
    - Local instance explanations
    - Feature contribution analysis
    - Visualization generation
    """
    
    def __init__(self, reports_dir: str = "reports/explainability"):
        """
        Initialize the ExplainabilityService.
        
        Args:
            reports_dir: Directory to save explanation plots and reports
        """
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Set matplotlib style for better plots
        plt.style.use('default')
        sns.set_palette("husl")
        
        logger.info(f"ExplainabilityService initialized with reports directory: {self.reports_dir}")
        logger.debug(f"Reports directory created/verified: {self.reports_dir.absolute()}")
    
    def _get_explainer(self, model, X: np.ndarray, feature_names: Optional[list] = None) -> Explainer:
        """
        Get appropriate SHAP explainer for the given model.
        
        Args:
            model: The trained model (sklearn, tensorflow, etc.)
            X: Training data
            feature_names: Names of features
            
        Returns:
            SHAP explainer object
        """
        try:
            # Try TreeExplainer for tree-based models
            if hasattr(model, 'feature_importances_') or hasattr(model, 'estimators_'):
                explainer = TreeExplainer(model)
                logger.info("Using TreeExplainer for tree-based model")
                logger.debug(f"Model type detected: Tree-based (has feature_importances_: {hasattr(model, 'feature_importances_')}, has estimators_: {hasattr(model, 'estimators_')})")
                
            # Try DeepExplainer for neural networks
            elif hasattr(model, 'predict') and hasattr(model, 'layers'):
                explainer = DeepExplainer(model, X[:100])  # Use subset for efficiency
                logger.info("Using DeepExplainer for neural network model")
                logger.debug(f"Model type detected: Neural Network (layers: {len(model.layers) if hasattr(model, 'layers') else 'N/A'})")
                
            # Fallback to KernelExplainer
            else:
                explainer = KernelExplainer(model.predict, X[:100])  # Use subset for efficiency
                logger.info("Using KernelExplainer as fallback")
                logger.debug("Model type: Generic (fallback explainer)")
                
            return explainer
            
        except Exception as e:
            logger.warning(f"Failed to create specific explainer, using KernelExplainer: {e}")
            logger.debug(f"Exception details: {type(e).__name__}: {str(e)}")
            return KernelExplainer(model.predict, X[:100])
    
    def _get_shap_values(self, explainer, X: np.ndarray) -> np.ndarray:
        """
        Get SHAP values from explainer, handling different model types.
        
        Args:
            explainer: SHAP explainer object
            X: Input data
            
        Returns:
            SHAP values array
        """
        try:
            if hasattr(explainer, 'shap_values'):
                shap_values = explainer.shap_values(X)
                # Handle multi-output models
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # Use first output
            else:
                shap_values = explainer(X).values
            
            # Handle AutoEncoder specific output (3D array)
            if len(shap_values.shape) == 3:
                # For AutoEncoder, we need to handle the 3D output
                # Take the mean across the last dimension
                shap_values = np.mean(shap_values, axis=-1)
            
            logger.debug(f"Successfully computed SHAP values with shape: {shap_values.shape}")
            return shap_values
            
        except Exception as e:
            logger.error(f"Failed to get SHAP values: {e}")
            logger.warning(f"Exception type: {type(e).__name__}")
            logger.warning(f"Exception details: {str(e)}")
            logger.info("Returning safe fallback (zeros) to avoid breaking the pipeline")
            
            # Return safe fallback with same shape as input
            fallback_shape = (X.shape[0], X.shape[1])
            fallback_values = np.zeros(fallback_shape)
            
            logger.info(f"Created fallback SHAP values with shape: {fallback_shape}")
            return fallback_values
    
    def generate_shap_global_explanation(self, model, X: np.ndarray, 
                                       feature_names: Optional[list] = None,
                                       max_display: int = 20) -> Dict[str, Any]:
        """
        Generate global SHAP explanation for the model.
        
        Args:
            model: The trained model
            X: Dataset for explanation (should be representative of training data)
            feature_names: Names of features
            max_display: Maximum number of features to display
            
        Returns:
            Dictionary with status and file path
        """
        try:
            logger.info("Generating global SHAP explanation...")
            
            # Get explainer
            explainer = self._get_explainer(model, X, feature_names)
            
            # Compute SHAP values
            logger.info("Computing SHAP values...")
            shap_values = self._get_shap_values(explainer, X)
            
            # Check if we got fallback values (all zeros)
            is_fallback = np.allclose(shap_values, 0)
            if is_fallback:
                logger.warning("Using fallback SHAP values (all zeros) - explanation may not be meaningful")
            
            # Create summary plot
            plt.figure(figsize=(12, 8))
            
            # Use feature names if provided
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
            
            # Create summary plot
            shap.summary_plot(
                shap_values, 
                X,
                feature_names=feature_names,
                max_display=max_display,
                show=False
            )
            
            # Save plot
            output_file = self.reports_dir / "shap_global_summary.png"
            # Ensure directory exists before saving
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured reports directory exists before saving: {self.reports_dir}")
            plt.tight_layout()
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Global SHAP explanation saved to: {output_file}")
            
            return {
                "status": "success" if not is_fallback else "success_with_fallback",
                "file": str(output_file),
                "shap_values_shape": shap_values.shape,
                "feature_count": len(feature_names),
                "is_fallback": is_fallback
            }
            
        except Exception as e:
            logger.error(f"Failed to generate global SHAP explanation: {e}")
            logger.warning("Attempting to continue with fallback values...")
            
            # Try to create a basic plot with fallback values
            try:
                # Create fallback SHAP values
                fallback_values = np.zeros((X.shape[0], X.shape[1]))
                
                # Use feature names if provided
                if feature_names is None:
                    feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
                
                # Create a simple plot
                plt.figure(figsize=(12, 8))
                plt.barh(range(len(feature_names)), np.mean(np.abs(fallback_values), axis=0))
                plt.yticks(range(len(feature_names)), feature_names)
                plt.xlabel('Mean Absolute SHAP Value (Fallback)')
                plt.title('Feature Importance (Fallback Values)')
                plt.gca().invert_yaxis()
                
                # Save plot
                output_file = self.reports_dir / "shap_global_summary_fallback.png"
                self.reports_dir.mkdir(parents=True, exist_ok=True)
                plt.tight_layout()
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info("Created fallback explanation plot")
                
                return {
                    "status": "success_with_fallback",
                    "file": str(output_file),
                    "shap_values_shape": fallback_values.shape,
                    "feature_count": len(feature_names),
                    "is_fallback": True,
                    "error": str(e)
                }
                
            except Exception as plot_error:
                logger.error(f"Failed to create fallback plot: {plot_error}")
                return {
                    "status": "error",
                    "error": f"Original error: {e}. Fallback plot error: {plot_error}"
                }
    
    def generate_shap_local_explanation(self, model, X: np.ndarray, 
                                      instance_index: int,
                                      feature_names: Optional[list] = None) -> Dict[str, Any]:
        """
        Generate local SHAP explanation for a specific instance.
        
        Args:
            model: The trained model
            X: Dataset containing the instance
            instance_index: Index of the instance to explain
            feature_names: Names of features
            
        Returns:
            Dictionary with status and file paths
        """
        try:
            logger.info(f"Generating local SHAP explanation for instance {instance_index}...")
            
            # Validate instance index
            if instance_index >= len(X):
                raise ValueError(f"Instance index {instance_index} out of range. Dataset has {len(X)} instances.")
            
            # Get the specific instance
            instance = X[instance_index:instance_index+1]
            
            # Get explainer
            explainer = self._get_explainer(model, X, feature_names)
            
            # Compute SHAP values for the instance
            logger.info("Computing SHAP values for instance...")
            shap_values = self._get_shap_values(explainer, instance)
            
            # Check if we got fallback values (all zeros)
            is_fallback = np.allclose(shap_values, 0)
            if is_fallback:
                logger.warning("Using fallback SHAP values (all zeros) for local explanation - explanation may not be meaningful")
            
            # Use feature names if provided
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
            
            # Generate force plot
            plt.figure(figsize=(12, 6))
            shap.force_plot(
                explainer.expected_value if hasattr(explainer, 'expected_value') else 0,
                shap_values[0],
                instance[0],
                feature_names=feature_names,
                show=False
            )
            
            force_plot_file = self.reports_dir / f"shap_local_instance_{instance_index}_force.png"
            # Ensure directory exists before saving
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured reports directory exists before saving force plot: {self.reports_dir}")
            plt.tight_layout()
            plt.savefig(force_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Generate waterfall plot
            plt.figure(figsize=(12, 8))
            try:
                # Try to get expected value
                expected_value = 0
                if hasattr(explainer, 'expected_value'):
                    if isinstance(explainer.expected_value, (list, np.ndarray)):
                        expected_value = explainer.expected_value[0] if len(explainer.expected_value) > 0 else 0
                    else:
                        expected_value = explainer.expected_value
                
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values[0],
                        base_values=expected_value,
                        data=instance[0],
                        feature_names=feature_names
                    ),
                    show=False
                )
            except Exception as e:
                logger.warning(f"Waterfall plot failed, skipping: {e}")
                # Create a simple bar plot instead
                plt.figure(figsize=(12, 8))
                plt.barh(range(len(feature_names)), shap_values[0])
                plt.yticks(range(len(feature_names)), feature_names)
                plt.xlabel('SHAP Value')
                plt.title(f'SHAP Values for Instance {instance_index}')
                plt.gca().invert_yaxis()
            
            waterfall_plot_file = self.reports_dir / f"shap_local_instance_{instance_index}_waterfall.png"
            # Ensure directory exists before saving
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured reports directory exists before saving waterfall plot: {self.reports_dir}")
            plt.tight_layout()
            plt.savefig(waterfall_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Local SHAP explanations saved for instance {instance_index}")
            
            return {
                "status": "success" if not is_fallback else "success_with_fallback",
                "instance_index": instance_index,
                "force_plot": str(force_plot_file),
                "waterfall_plot": str(waterfall_plot_file),
                "shap_values": shap_values[0].tolist(),
                "feature_names": feature_names,
                "is_fallback": is_fallback
            }
            
        except Exception as e:
            logger.error(f"Failed to generate local SHAP explanation: {e}")
            logger.warning("Attempting to continue with fallback values...")
            
            # Try to create basic plots with fallback values
            try:
                # Create fallback SHAP values
                fallback_values = np.zeros((1, X.shape[1]))
                
                # Use feature names if provided
                if feature_names is None:
                    feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
                
                # Create simple fallback plots
                plt.figure(figsize=(12, 6))
                plt.barh(range(len(feature_names)), fallback_values[0])
                plt.yticks(range(len(feature_names)), feature_names)
                plt.xlabel('SHAP Value (Fallback)')
                plt.title(f'SHAP Values for Instance {instance_index} (Fallback)')
                plt.gca().invert_yaxis()
                
                force_plot_file = self.reports_dir / f"shap_local_instance_{instance_index}_force_fallback.png"
                self.reports_dir.mkdir(parents=True, exist_ok=True)
                plt.tight_layout()
                plt.savefig(force_plot_file, dpi=300, bbox_inches='tight')
                plt.close()
                
                # Create waterfall plot
                plt.figure(figsize=(12, 8))
                plt.barh(range(len(feature_names)), fallback_values[0])
                plt.yticks(range(len(feature_names)), feature_names)
                plt.xlabel('SHAP Value (Fallback)')
                plt.title(f'Waterfall Plot for Instance {instance_index} (Fallback)')
                plt.gca().invert_yaxis()
                
                waterfall_plot_file = self.reports_dir / f"shap_local_instance_{instance_index}_waterfall_fallback.png"
                plt.tight_layout()
                plt.savefig(waterfall_plot_file, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info("Created fallback local explanation plots")
                
                return {
                    "status": "success_with_fallback",
                    "instance_index": instance_index,
                    "force_plot": str(force_plot_file),
                    "waterfall_plot": str(waterfall_plot_file),
                    "shap_values": fallback_values[0].tolist(),
                    "feature_names": feature_names,
                    "is_fallback": True,
                    "error": str(e)
                }
                
            except Exception as plot_error:
                logger.error(f"Failed to create fallback local plots: {plot_error}")
                return {
                    "status": "error",
                    "error": f"Original error: {e}. Fallback plot error: {plot_error}",
                    "instance_index": instance_index
                }
    
    def feature_contribution_analysis(self, model, X: np.ndarray, 
                                    feature_names: Optional[list] = None) -> Dict[str, Any]:
        """
        Compute feature contribution analysis using mean absolute SHAP values.
        
        Args:
            model: The trained model
            X: Dataset for analysis
            feature_names: Names of features
            
        Returns:
            Dictionary with feature importance scores
        """
        try:
            logger.info("Computing feature contribution analysis...")
            
            # Get explainer
            explainer = self._get_explainer(model, X, feature_names)
            
            # Compute SHAP values
            logger.info("Computing SHAP values for feature analysis...")
            shap_values = self._get_shap_values(explainer, X)
            
            # Check if we got fallback values (all zeros)
            is_fallback = np.allclose(shap_values, 0)
            if is_fallback:
                logger.warning("Using fallback SHAP values (all zeros) for feature analysis - results may not be meaningful")
            
            # Compute mean absolute SHAP values
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            
            # Use feature names if provided
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
            
            # Create feature importance dictionary
            feature_importance = {
                feature_names[i]: float(mean_abs_shap[i])
                for i in range(len(feature_names))
            }
            
            # Sort by importance
            sorted_features = sorted(
                feature_importance.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            # Create visualization
            plt.figure(figsize=(12, 8))
            features, importances = zip(*sorted_features[:20])  # Top 20 features
            
            plt.barh(range(len(features)), importances)
            plt.yticks(range(len(features)), features)
            plt.xlabel('Mean Absolute SHAP Value')
            plt.title('Feature Importance (Mean Absolute SHAP Values)')
            plt.gca().invert_yaxis()
            
            # Save plot
            output_file = self.reports_dir / "feature_importance_analysis.png"
            # Ensure directory exists before saving
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured reports directory exists before saving feature analysis plot: {self.reports_dir}")
            plt.tight_layout()
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Feature contribution analysis completed. Plot saved to: {output_file}")
            
            return {
                "status": "success" if not is_fallback else "success_with_fallback",
                "feature_importance": dict(sorted_features),
                "top_features": sorted_features[:10],  # Top 10 features
                "plot_file": str(output_file),
                "total_features": len(feature_names),
                "is_fallback": is_fallback
            }
            
        except Exception as e:
            logger.error(f"Failed to compute feature contribution analysis: {e}")
            logger.warning("Attempting to continue with fallback values...")
            
            # Try to create a basic plot with fallback values
            try:
                # Create fallback feature importance
                if feature_names is None:
                    feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
                
                # Create equal importance for all features (fallback)
                fallback_importance = {feature: 1.0 / len(feature_names) for feature in feature_names}
                sorted_features = sorted(fallback_importance.items(), key=lambda x: x[1], reverse=True)
                
                # Create visualization
                plt.figure(figsize=(12, 8))
                features, importances = zip(*sorted_features[:20])
                
                plt.barh(range(len(features)), importances)
                plt.yticks(range(len(features)), features)
                plt.xlabel('Feature Importance (Fallback)')
                plt.title('Feature Importance (Fallback Values)')
                plt.gca().invert_yaxis()
                
                # Save plot
                output_file = self.reports_dir / "feature_importance_analysis_fallback.png"
                self.reports_dir.mkdir(parents=True, exist_ok=True)
                plt.tight_layout()
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info("Created fallback feature importance plot")
                
                return {
                    "status": "success_with_fallback",
                    "feature_importance": dict(sorted_features),
                    "top_features": sorted_features[:10],
                    "plot_file": str(output_file),
                    "total_features": len(feature_names),
                    "is_fallback": True,
                    "error": str(e)
                }
                
            except Exception as plot_error:
                logger.error(f"Failed to create fallback feature plot: {plot_error}")
                return {
                    "status": "error",
                    "error": f"Original error: {e}. Fallback plot error: {plot_error}"
                }
    
    def generate_comprehensive_explanation(self, model, X: np.ndarray, 
                                         instance_index: Optional[int] = None,
                                         feature_names: Optional[list] = None) -> Dict[str, Any]:
        """
        Generate comprehensive SHAP explanations including global and local analysis.
        
        Args:
            model: The trained model
            X: Dataset for analysis
            instance_index: Optional instance index for local explanation
            feature_names: Names of features
            
        Returns:
            Dictionary with all explanation results
        """
        try:
            logger.info("Generating comprehensive SHAP explanations...")
            
            results = {
                "status": "success",
                "timestamp": pd.Timestamp.now().isoformat(),
                "dataset_shape": X.shape
            }
            
            # Generate global explanation
            global_result = self.generate_shap_global_explanation(model, X, feature_names)
            results["global_explanation"] = global_result
            
            # Generate feature contribution analysis
            feature_result = self.feature_contribution_analysis(model, X, feature_names)
            results["feature_analysis"] = feature_result
            
            # Generate local explanation if instance index provided
            if instance_index is not None:
                local_result = self.generate_shap_local_explanation(
                    model, X, instance_index, feature_names
                )
                results["local_explanation"] = local_result
            
            logger.info("Comprehensive SHAP explanations generated successfully")
            return results
            
        except Exception as e:
            logger.error(f"Failed to generate comprehensive explanations: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def cleanup_plots(self) -> Dict[str, Any]:
        """
        Clean up all generated plot files.
        
        Returns:
            Dictionary with cleanup status
        """
        try:
            plot_files = list(self.reports_dir.glob("*.png"))
            for file in plot_files:
                file.unlink()
            
            logger.info(f"Cleaned up {len(plot_files)} plot files")
            return {
                "status": "success",
                "files_removed": len(plot_files)
            }
            
        except Exception as e:
            logger.error(f"Failed to cleanup plots: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
