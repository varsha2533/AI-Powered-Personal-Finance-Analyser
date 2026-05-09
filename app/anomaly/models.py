"""
ML Model Wrappers for Anomaly Detection

This module contains wrapper classes for various anomaly detection algorithms
including Isolation Forest, Local Outlier Factor (LOF), and AutoEncoders.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
from datetime import datetime
import logging
import pickle
import os

# ML Libraries
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available. Isolation Forest and LOF will not work.")

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logging.warning("TensorFlow not available. AutoEncoder will not work.")

logger = logging.getLogger(__name__)


class AnomalyDetector(ABC):
    """
    Abstract base class for anomaly detection models.
    
    All anomaly detection models should inherit from this class and implement
    the required methods for training and inference.
    """
    
    def __init__(self, name: str, **kwargs):
        """
        Initialize the anomaly detector.
        
        Args:
            name: Name of the detector
            **kwargs: Additional model-specific parameters
        """
        self.name = name
        self.model = None
        self.is_trained = False
        self.training_params = kwargs
        self.feature_names = []
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        
    @abstractmethod
    def train(self, X: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Train the anomaly detection model.
        
        Args:
            X: Training data as numpy array
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training metrics and information
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly scores for given data.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Anomaly scores (higher values indicate more anomalous)
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of anomaly for given data.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Probability scores for anomalies
        """
        pass
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path where to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Create directory if it doesn't exist (only if there's a directory path)
        dir_path = os.path.dirname(filepath)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        # Save model state
        model_state = {
            'model': self.model,
            'is_trained': self.is_trained,
            'feature_names': self.feature_names,
            'training_params': self.training_params,
            'scaler': self.scaler
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_state, f)
        
        logger.info(f"Saved {self.name} model to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_state = pickle.load(f)
        
        self.model = model_state['model']
        self.is_trained = model_state['is_trained']
        self.feature_names = model_state.get('feature_names', [])
        self.training_params = model_state.get('training_params', {})
        self.scaler = model_state.get('scaler')
        
        logger.info(f"Loaded {self.name} model from {filepath}")


class IsolationForestDetector(AnomalyDetector):
    """
    Isolation Forest anomaly detection model wrapper.
    
    Isolation Forest is an unsupervised learning algorithm that isolates observations
    by randomly selecting a feature and then randomly selecting a split value between
    the maximum and minimum values of the selected feature.
    """
    
    def __init__(self, contamination: float = 0.1, **kwargs):
        """
        Initialize Isolation Forest detector.
        
        Args:
            contamination: Expected proportion of anomalies in the dataset
            **kwargs: Additional parameters for Isolation Forest
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for IsolationForestDetector")
        
        super().__init__("IsolationForest", contamination=contamination, **kwargs)
        self.contamination = contamination
        
        # Initialize the Isolation Forest model
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            **kwargs
        )
    
    def train(self, X: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Train the Isolation Forest model.
        
        Args:
            X: Training data as numpy array
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training metrics
        """
        logger.info(f"Training Isolation Forest with contamination={self.contamination}")
        
        try:
            # Fit the scaler
            X_scaled = self.scaler.fit_transform(X)
            
            # Train the model
            self.model.fit(X_scaled)
            
            # Get training scores
            train_scores = self.model.score_samples(X_scaled)
            
            # Calculate training metrics
            train_metrics = {
                "mean_score": float(np.mean(train_scores)),
                "std_score": float(np.std(train_scores)),
                "min_score": float(np.min(train_scores)),
                "max_score": float(np.max(train_scores)),
                "contamination": self.contamination,
                "n_samples": X.shape[0],
                "n_features": X.shape[1]
            }
            
            self.is_trained = True
            logger.info(f"Successfully trained Isolation Forest with {X.shape[0]} samples")
            
            return train_metrics
            
        except Exception as e:
            logger.error(f"Failed to train Isolation Forest: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly scores using Isolation Forest.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Anomaly scores (higher values indicate more anomalous)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        try:
            # Scale the input data
            X_scaled = self.scaler.transform(X)
            
            # Get anomaly scores (negative scores indicate anomalies)
            scores = self.model.score_samples(X_scaled)
            
            # Convert to positive anomaly scores (higher = more anomalous)
            anomaly_scores = -scores
            
            return anomaly_scores
            
        except Exception as e:
            logger.error(f"Failed to predict with Isolation Forest: {str(e)}")
            raise
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of anomaly using Isolation Forest.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Probability scores for anomalies
        """
        scores = self.predict(X)
        
        # Normalize scores to 0-1 range using min-max scaling
        min_score, max_score = np.min(scores), np.max(scores)
        if max_score > min_score:
            probabilities = (scores - min_score) / (max_score - min_score)
        else:
            probabilities = np.zeros_like(scores)
        
        return probabilities


class LOFDetector(AnomalyDetector):
    """
    Local Outlier Factor (LOF) anomaly detection model wrapper.
    
    LOF is a density-based algorithm that compares the local density of a point
    to the local densities of its neighbors to identify outliers.
    """
    
    def __init__(self, n_neighbors: int = 20, contamination: float = 0.1, **kwargs):
        """
        Initialize LOF detector.
        
        Args:
            n_neighbors: Number of neighbors to consider
            contamination: Expected proportion of anomalies
            **kwargs: Additional parameters for LOF
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for LOFDetector")
        
        super().__init__("LOF", n_neighbors=n_neighbors, contamination=contamination, **kwargs)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        
        # Initialize the LOF model
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=True,  # Enable novelty detection for prediction
            **kwargs
        )
    
    def train(self, X: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Train the LOF model.
        
        Args:
            X: Training data as numpy array
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training metrics
        """
        logger.info(f"Training LOF with n_neighbors={self.n_neighbors}")
        
        try:
            # Fit the scaler
            X_scaled = self.scaler.fit_transform(X)
            
            # Train the model
            self.model.fit(X_scaled)
            
            # Get training scores using negative_outlier_factor_
            train_scores = -self.model.negative_outlier_factor_
            
            # Calculate training metrics
            train_metrics = {
                "mean_score": float(np.mean(train_scores)),
                "std_score": float(np.std(train_scores)),
                "min_score": float(np.min(train_scores)),
                "max_score": float(np.max(train_scores)),
                "n_neighbors": self.n_neighbors,
                "contamination": self.contamination,
                "n_samples": X.shape[0],
                "n_features": X.shape[1]
            }
            
            self.is_trained = True
            logger.info(f"Successfully trained LOF with {X.shape[0]} samples")
            
            return train_metrics
            
        except Exception as e:
            logger.error(f"Failed to train LOF: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly scores using LOF.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Anomaly scores (higher values indicate more anomalous)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        try:
            # Scale the input data
            X_scaled = self.scaler.transform(X)
            
            # Get anomaly scores
            scores = self.model.score_samples(X_scaled)
            
            # Convert to positive anomaly scores (higher = more anomalous)
            anomaly_scores = -scores
            
            return anomaly_scores
            
        except Exception as e:
            logger.error(f"Failed to predict with LOF: {str(e)}")
            raise
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of anomaly using LOF.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Probability scores for anomalies
        """
        scores = self.predict(X)
        
        # Normalize scores to 0-1 range using min-max scaling
        min_score, max_score = np.min(scores), np.max(scores)
        if max_score > min_score:
            probabilities = (scores - min_score) / (max_score - min_score)
        else:
            probabilities = np.zeros_like(scores)
        
        return probabilities


class AutoEncoderDetector(AnomalyDetector):
    """
    AutoEncoder-based anomaly detection model wrapper.
    
    AutoEncoders learn to reconstruct normal data and use reconstruction error
    as an anomaly score. Higher reconstruction errors indicate anomalies.
    """
    
    def __init__(self, encoding_dim: int = 32, **kwargs):
        """
        Initialize AutoEncoder detector.
        
        Args:
            encoding_dim: Dimension of the encoded representation
            **kwargs: Additional parameters for AutoEncoder
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for AutoEncoderDetector")
        
        super().__init__("AutoEncoder", encoding_dim=encoding_dim, **kwargs)
        self.encoding_dim = encoding_dim
        self.reconstruction_threshold = None
        
        # Model components
        self.encoder = None
        self.decoder = None
        self.autoencoder = None
        
        # Training parameters
        self.epochs = kwargs.get('epochs', 50)
        self.batch_size = kwargs.get('batch_size', 32)
        self.validation_split = kwargs.get('validation_split', 0.2)
        self.learning_rate = kwargs.get('learning_rate', 0.001)
    
    def _build_autoencoder(self, input_dim: int) -> None:
        """
        Build the autoencoder architecture.
        
        Args:
            input_dim: Number of input features
        """
        # Encoder
        encoder_input = keras.Input(shape=(input_dim,))
        encoded = layers.Dense(input_dim // 2, activation='relu')(encoder_input)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(input_dim // 2, activation='relu')(encoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.Dense(input_dim, activation='linear')(decoded)
        
        # Create models
        self.encoder = Model(encoder_input, encoded, name='encoder')
        self.autoencoder = Model(encoder_input, decoded, name='autoencoder')
        
        # Compile the autoencoder
        self.autoencoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        logger.info(f"Built autoencoder with input_dim={input_dim}, encoding_dim={self.encoding_dim}")
    
    def train(self, X: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Train the AutoEncoder model.
        
        Args:
            X: Training data as numpy array
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training metrics
        """
        logger.info(f"Training AutoEncoder with encoding_dim={self.encoding_dim}")
        
        try:
            # Update training parameters if provided
            self.epochs = kwargs.get('epochs', self.epochs)
            self.batch_size = kwargs.get('batch_size', self.batch_size)
            self.validation_split = kwargs.get('validation_split', self.validation_split)
            
            # Fit the scaler
            X_scaled = self.scaler.fit_transform(X)
            
            # Build the autoencoder
            self._build_autoencoder(X_scaled.shape[1])
            
            # Train the autoencoder
            history = self.autoencoder.fit(
                X_scaled, X_scaled,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=self.validation_split,
                verbose=0
            )
            
            # Calculate reconstruction errors for training data
            reconstructed = self.autoencoder.predict(X_scaled, verbose=0)
            reconstruction_errors = np.mean((X_scaled - reconstructed) ** 2, axis=1)
            
            # Set reconstruction threshold (95th percentile)
            self.reconstruction_threshold = np.percentile(reconstruction_errors, 95)
            
            # Calculate training metrics
            train_metrics = {
                "final_loss": float(history.history['loss'][-1]),
                "final_val_loss": float(history.history['val_loss'][-1]),
                "mean_reconstruction_error": float(np.mean(reconstruction_errors)),
                "std_reconstruction_error": float(np.std(reconstruction_errors)),
                "reconstruction_threshold": float(self.reconstruction_threshold),
                "encoding_dim": self.encoding_dim,
                "epochs": self.epochs,
                "n_samples": X.shape[0],
                "n_features": X.shape[1]
            }
            
            self.is_trained = True
            logger.info(f"Successfully trained AutoEncoder with {X.shape[0]} samples")
            
            return train_metrics
            
        except Exception as e:
            logger.error(f"Failed to train AutoEncoder: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly scores using AutoEncoder reconstruction error.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Anomaly scores based on reconstruction error
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        try:
            # Scale the input data
            X_scaled = self.scaler.transform(X)
            
            # Get reconstructions
            reconstructed = self.autoencoder.predict(X_scaled, verbose=0)
            
            # Calculate reconstruction errors
            reconstruction_errors = np.mean((X_scaled - reconstructed) ** 2, axis=1)
            
            # Convert to anomaly scores (higher error = more anomalous)
            anomaly_scores = reconstruction_errors
            
            return anomaly_scores
            
        except Exception as e:
            logger.error(f"Failed to predict with AutoEncoder: {str(e)}")
            raise
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of anomaly using AutoEncoder.
        
        Args:
            X: Input data as numpy array
            
        Returns:
            Probability scores for anomalies
        """
        scores = self.predict(X)
        
        # Normalize scores to 0-1 range using the reconstruction threshold
        if self.reconstruction_threshold is not None and self.reconstruction_threshold > 0:
            probabilities = np.clip(scores / self.reconstruction_threshold, 0, 1)
        else:
            # Fallback to min-max scaling
            min_score, max_score = np.min(scores), np.max(scores)
            if max_score > min_score:
                probabilities = (scores - min_score) / (max_score - min_score)
            else:
                probabilities = np.zeros_like(scores)
        
        return probabilities
    
    def set_reconstruction_threshold(self, threshold: float) -> None:
        """
        Set the reconstruction error threshold for anomaly detection.
        
        Args:
            threshold: Reconstruction error threshold
        """
        self.reconstruction_threshold = threshold
        logger.info(f"Set reconstruction threshold to {threshold}")
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained AutoEncoder model to disk.
        
        Args:
            filepath: Path where to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save TensorFlow models
        model_dir = filepath.replace('.pkl', '_tf')
        os.makedirs(model_dir, exist_ok=True)
        self.autoencoder.save(f"{model_dir}/autoencoder.keras")
        self.encoder.save(f"{model_dir}/encoder.keras")
        
        # Save other model state
        model_state = {
            'is_trained': self.is_trained,
            'feature_names': self.feature_names,
            'training_params': self.training_params,
            'scaler': self.scaler,
            'encoding_dim': self.encoding_dim,
            'reconstruction_threshold': self.reconstruction_threshold,
            'model_dir': model_dir
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_state, f)
        
        logger.info(f"Saved AutoEncoder model to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained AutoEncoder model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_state = pickle.load(f)
        
        # Load TensorFlow models
        model_dir = model_state.get('model_dir', filepath.replace('.pkl', '_tf'))
        self.autoencoder = keras.models.load_model(f"{model_dir}/autoencoder.keras")
        self.encoder = keras.models.load_model(f"{model_dir}/encoder.keras")
        
        # Load other state
        self.is_trained = model_state['is_trained']
        self.feature_names = model_state.get('feature_names', [])
        self.training_params = model_state.get('training_params', {})
        self.scaler = model_state.get('scaler')
        self.encoding_dim = model_state.get('encoding_dim', 32)
        self.reconstruction_threshold = model_state.get('reconstruction_threshold')
        
        logger.info(f"Loaded AutoEncoder model from {filepath}")
