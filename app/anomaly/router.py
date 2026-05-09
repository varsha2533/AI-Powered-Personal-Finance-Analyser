"""
FastAPI Router for Anomaly Detection Endpoints

This module provides REST API endpoints for anomaly detection operations
including model training, inference, and management.
"""

from typing import List, Dict, Optional, Any
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
import logging

from app.db import get_db
from app.crud import list_transactions
from .pipeline import AnomalyDetectionPipeline
from .models import IsolationForestDetector, LOFDetector, AutoEncoderDetector
import numpy as np  
import pandas as pd
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/anomaly-detection", tags=["Anomaly Detection"])

# Global pipeline instance (in production, this should be managed properly)
_pipeline: Optional[AnomalyDetectionPipeline] = None


def get_pipeline() -> AnomalyDetectionPipeline:
    """
    Get or create the anomaly detection pipeline instance.
    
    Returns:
        AnomalyDetectionPipeline instance
    """
    global _pipeline
    if _pipeline is None:
        _pipeline = AnomalyDetectionPipeline()
    return _pipeline


@router.post("/train", status_code=status.HTTP_201_CREATED)
async def train_models(
    validation_split: float = Query(0.2, ge=0.1, le=0.5, description="Validation split ratio"),
    contamination: float = Query(0.1, ge=0.01, le=0.5, description="Expected anomaly rate"),
    n_neighbors: int = Query(20, ge=5, le=100, description="Number of neighbors for LOF"),
    encoding_dim: int = Query(32, ge=8, le=128, description="AutoEncoder encoding dimension"),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """
    Train anomaly detection models using transaction data.
    
    This endpoint trains multiple anomaly detection models (Isolation Forest, LOF, AutoEncoder)
    using historical transaction data and returns training metrics.
    
    Args:
        validation_split: Fraction of data to use for validation
        contamination: Expected proportion of anomalies in the dataset
        n_neighbors: Number of neighbors for Local Outlier Factor
        encoding_dim: Encoding dimension for AutoEncoder
        db: Database session
        
    Returns:
        Dictionary containing training results and metrics
    """
    try:
        # Get pipeline instance
        pipeline = get_pipeline()
        
        # Configure models with parameters (with TensorFlow fallback)
        try:
            pipeline.models = [
                IsolationForestDetector(contamination=contamination),
                LOFDetector(n_neighbors=n_neighbors, contamination=contamination),
                AutoEncoderDetector(encoding_dim=encoding_dim)
            ]
        except ImportError as e:
            logger.warning(f"TensorFlow not available. Using only Isolation Forest and LOF: {e}")
            pipeline.models = [
                IsolationForestDetector(contamination=contamination),
                LOFDetector(n_neighbors=n_neighbors, contamination=contamination)
            ]
        
        logger.info("Training models with database transactions")
        
        # Train models using database session directly
        training_results = pipeline.train_models(
            db,  # Pass database session directly
            validation_split=validation_split
        )
        
        # Optimize thresholds using database session
        thresholds = pipeline.optimize_thresholds(db)
        
        return {
            "message": "Models trained successfully",
            "training_results": training_results,
            "optimized_thresholds": thresholds,
            "training_samples": len(transaction_data),
            "models_trained": list(training_results.keys())
        }
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}"
        )


@router.post("/detect")
async def detect_anomalies(
    transaction_ids: List[int] = Query(..., description="List of transaction IDs to analyze"),
    ensemble_method: str = Query("voting", description="Ensemble method: voting, average, max"),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """
    Detect anomalies in specified transactions.
    
    This endpoint analyzes transactions for anomalies using the trained models
    and returns detailed anomaly detection results.
    
    Args:
        transaction_ids: List of transaction IDs to analyze
        ensemble_method: Method to combine model predictions
        db: Database session
        
    Returns:
        Dictionary containing anomaly detection results
    """
    try:
        pipeline = get_pipeline()
        
        if not pipeline.trained_models:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No trained models available. Train models first."
            )
        
        # Get transactions from database
        transactions = []
        for tx_id in transaction_ids:
            # This would need to be implemented in crud.py
            # For now, we'll use a placeholder
            tx = db.query(models.Transaction).filter(models.Transaction.id == tx_id).first()
            if tx:
                transactions.append({
                    "id": tx.id,
                    "user_id": tx.user_id,
                    "amount": tx.amount,
                    "category": tx.category,
                    "timestamp": tx.timestamp.isoformat() if tx.timestamp else None
                })
        
        if not transactions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid transactions found"
            )
        
        # Detect anomalies
        results = pipeline.detect_anomalies(transactions, ensemble_method=ensemble_method)
        
        # Count anomalies
        anomaly_count = sum(1 for r in results if r["is_anomaly"])
        
        return {
            "message": "Anomaly detection completed",
            "total_transactions": len(results),
            "anomalies_detected": anomaly_count,
            "anomaly_rate": anomaly_count / len(results) if results else 0,
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Anomaly detection failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Anomaly detection failed: {str(e)}"
        )


@router.get("/status")
async def get_pipeline_status() -> Dict[str, Any]:
    """
    Get the current status of the anomaly detection pipeline.
    
    Returns:
        Dictionary containing pipeline status information
    """
    pipeline = get_pipeline()
    
    return {
        "models_available": list(pipeline.trained_models.keys()),
        "models_trained": len(pipeline.trained_models),
        "confidence_threshold": pipeline.confidence_threshold,
        "feature_count": len(pipeline.feature_names),
        "feature_names": pipeline.feature_names,
        "optimized_thresholds": pipeline.thresholds,
        "training_metrics": pipeline.training_metrics
    }


@router.post("/save")
async def save_pipeline(
    filepath: str = Query("models/anomaly_pipeline.json", description="Path to save pipeline")
) -> Dict[str, str]:
    """
    Save the trained pipeline to disk.
    
    Args:
        filepath: Path where to save the pipeline
        
    Returns:
        Success message
    """
    try:
        pipeline = get_pipeline()
        
        if not pipeline.trained_models:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No trained models to save"
            )
        
        pipeline.save_pipeline(filepath)
        
        return {
            "message": "Pipeline saved successfully",
            "filepath": filepath
        }
        
    except Exception as e:
        logger.error(f"Failed to save pipeline: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save pipeline: {str(e)}"
        )


@router.post("/load")
async def load_pipeline(
    filepath: str = Query("models/anomaly_pipeline.json", description="Path to load pipeline from")
) -> Dict[str, str]:
    """
    Load a trained pipeline from disk.
    
    Args:
        filepath: Path to the saved pipeline
        
    Returns:
        Success message
    """
    try:
        pipeline = get_pipeline()
        pipeline.load_pipeline(filepath)
        
        return {
            "message": "Pipeline loaded successfully",
            "filepath": filepath,
            "models_loaded": list(pipeline.trained_models.keys())
        }
        
    except Exception as e:
        logger.error(f"Failed to load pipeline: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load pipeline: {str(e)}"
        )


@router.post("/reset")
async def reset_pipeline() -> Dict[str, str]:
    """
    Reset the pipeline and clear all trained models.
    
    Returns:
        Success message
    """
    global _pipeline
    _pipeline = None
    
    return {
        "message": "Pipeline reset successfully"
    }


@router.get("/models/{model_name}/info")
async def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    Get detailed information about a specific model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Dictionary containing model information
    """
    pipeline = get_pipeline()
    
    if model_name not in pipeline.trained_models:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_name}' not found"
        )
    
    model = pipeline.trained_models[model_name]
    
    return {
        "model_name": model.name,
        "is_trained": model.is_trained,
        "training_params": model.training_params,
        "feature_names": model.feature_names,
        "training_metrics": pipeline.training_metrics.get(model_name, {}),
        "optimized_threshold": pipeline.thresholds.get(model_name, pipeline.confidence_threshold)
    }
