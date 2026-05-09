"""
Anomaly Detection Engine Module

This module provides a comprehensive anomaly detection system for financial transactions
using multiple ML algorithms including Isolation Forest, Local Outlier Factor (LOF),
and AutoEncoders.

Components:
- models: ML model wrappers and implementations
- pipeline: Training and inference pipeline
- router: FastAPI endpoints for anomaly detection
- utils: Helper functions for preprocessing and feature engineering
"""

from .models import AnomalyDetector, IsolationForestDetector, LOFDetector, AutoEncoderDetector
from .pipeline import AnomalyDetectionPipeline
from .router import router as anomaly_router
from .utils import preprocess_transactions, extract_features

__all__ = [
    "AnomalyDetector",
    "IsolationForestDetector", 
    "LOFDetector",
    "AutoEncoderDetector",
    "AnomalyDetectionPipeline",
    "anomaly_router",
    "preprocess_transactions",
    "extract_features"
]
