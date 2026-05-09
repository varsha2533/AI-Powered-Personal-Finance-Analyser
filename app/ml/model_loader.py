#!/usr/bin/env python3
"""
Thread-safe model loader for OptimizedEnsembleModel.

This module provides a centralized way to load and access the ML model
across the entire application, ensuring it's loaded only once per process.
"""

import os
import logging
from typing import Optional, Any
from threading import Lock

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global cache with thread safety
_model_cache = None
_model_lock = Lock()

def get_shared_model() -> Optional[Any]:
    """
    Get or create the shared model instance.
    
    Returns:
        The cached model instance or None if loading is disabled or failed.
        
    Example:
        model = get_shared_model()
        if model:
            result = model.predict_anomaly(transaction_data)
    """
    global _model_cache
    
    from app.ml_loader import ML_DISABLED
    # Check if model loading is disabled
    if ML_DISABLED:
        logger.warning("ML model loading is disabled via DISABLE_ML environment variable")
        return None
    
    # Fast path: return cached model if available
    if _model_cache is not None:
        logger.debug("Returning cached model instance")
        return _model_cache
    
    # Slow path: load model with thread safety
    with _model_lock:
        # Double-checked locking pattern
        if _model_cache is None:
            try:
                logger.info("Loading OptimizedEnsembleModel...")
                from app.ml_loader import load_ml_model
                _model_cache = load_ml_model()
                if _model_cache is not None:
                    logger.info("Successfully loaded OptimizedEnsembleModel")
                else:
                    logger.warning("Model loading returned None (disabled or failed)")
            except ImportError as e:
                logger.error(f"Failed to import model dependencies: {e}")
                _model_cache = None
            except Exception as e:
                logger.error(f"Unexpected error loading model: {e}", exc_info=True)
                _model_cache = None
    
    return _model_cache

def clear_model_cache() -> None:
    """
    Clear the cached model instance.
    
    This is primarily useful for testing or when you need to force a reload.
    """
    global _model_cache
    with _model_lock:
        if _model_cache is not None:
            logger.info("Clearing cached model instance")
            _model_cache = None

# Optional: Preload the model when this module is imported
if os.getenv("PRELOAD_ML", "0") in ("1", "true", "True"):
    if os.getenv("DISABLE_ML", "0") not in ("1", "true", "True"):
        logger.info("Preloading model as PRELOAD_ML is enabled")
        get_shared_model()
    else:
        logger.info("Skipping preload as DISABLE_ML is set")
