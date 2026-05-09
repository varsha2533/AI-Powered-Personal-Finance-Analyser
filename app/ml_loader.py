# app/ml_loader.py
import os
import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict
import joblib
logger = logging.getLogger(__name__)

# Default model directory relative to project root (overridable via MODEL_DIR)
DEFAULT_MODEL_DIR = str(Path(__file__).parent.parent / "models.DISABLED" / 
                       "phase4_retrained_augmented" / 
                       "v2_retrained_augmented_20250903_143035")

# cached singleton
_model_singleton = None

def _ml_disabled() -> bool:
    """
    Return True when ML should be disabled for this process.
    
    Rules:
    - If process is API (APP_PROCESS_ROLE=api): Always disable ML loading
    - If process is worker (APP_PROCESS_ROLE=worker): Only disable if DISABLE_ML is set
    - Default: Be conservative and disable ML
    """
    process_role = os.getenv("APP_PROCESS_ROLE", "").lower()
    
    # API process should never load ML models
    if process_role == "api":
        return True
        
    # Worker process only checks DISABLE_ML
    if process_role == "worker":
        return os.getenv("DISABLE_ML", "0").lower() in ("1", "true", "yes")
    
    # Default: be safe and disable ML
    return True

def _safe_load(path: str) -> Any:
    """
    Loads artifacts safely based on file extension.
    - .json → json.load
    - .pkl  → joblib.load (correct loader for v2 artifacts)
    - else  → pickle.load
    """
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".json":
        with open(p, "r") as f:
            return json.load(f)

    if ext == ".pkl":
        return joblib.load(p)

    # fallback
    with open(p, "rb") as f:
        return pickle.load(f)

def _get_stub_model() -> Any:
    """A very small stub used when API intentionally disables ML."""
    class StubModel:
        def __init__(self):
            self.model_version = "stub"
            self.optimized_threshold = 0.5

        def predict_anomaly(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "is_anomaly": False,
                "probability": 0.0,
                "confidence": 0.0,
                "model_version": "stub",
                "threshold": self.optimized_threshold,
                "error": "ML disabled in this process"
            }

        def shap_explain(self, *_args, **_kwargs):
            return {"error": "ML disabled"}

        def lime_explain(self, *_args, **_kwargs):
            return {"error": "ML disabled"}

        def nlp_explain(self, *_args, **_kwargs):
            return {"error": "ML disabled"}

    return StubModel()

def _get_mock_model() -> Any:
    """A simple mock for local testing fallback."""
    import random
    class MockModel:
        def __init__(self):
            self.model_version = "mock"
            self.optimized_threshold = 0.51
        def predict_anomaly(self, transaction):
            score = random.uniform(0.0, 1.0)
            return {"is_anomaly": score >= self.optimized_threshold, "probability": float(score), "threshold": self.optimized_threshold, "model_version": self.model_version}
        def shap_explain(self, *_a, **_k): return {"error": "mock"}
        def lime_explain(self, *_a, **_k): return {"error": "mock"}
        def nlp_explain(self, *_a, **_k): return {"error": "mock"}
    return MockModel()

def _get_optimized_model():
    """Load the real OptimizedEnsembleModel from MODEL_DIR (or DEFAULT_MODEL_DIR)."""
    project_root = Path(__file__).parent.parent
    model_dir_env = os.getenv("MODEL_DIR", DEFAULT_MODEL_DIR)
    model_dir = Path(model_dir_env)
    logger.info("Attempting to load optimized model from: %s", model_dir)

    if not model_dir.exists():
        raise RuntimeError(f"Model directory not found: {model_dir}")

    # Define required files and their corresponding attribute names
    model_files = {
        "base_models.pkl": "base_models",
        "meta_learner.pkl": "meta_learner",
        "balanced_models.pkl": "balanced_models",
        "scaler.pkl": "scaler",
        "label_encoders.pkl": "label_encoders"
    }
    
    # Verify presence of all required files
    missing = [f for f in model_files if not (model_dir / f).exists()]
    if missing:
        raise RuntimeError(f"Missing model files in {model_dir}: {missing}")

    # Import class and instantiate
    from app.ml.optimized_ensemble_model import OptimizedEnsembleModel
    model = OptimizedEnsembleModel()

    # Load and attach each model component
    try:
        for file_name, attr_name in model_files.items():
            file_path = model_dir / file_name
            logger.debug("Loading %s from %s", attr_name, file_path)
            loaded_obj = _safe_load(str(file_path))
            
            # Special handling for base_models to ensure it's a dict
            if attr_name == 'base_models' and not isinstance(loaded_obj, dict):
                logger.warning("base_models is not a dict, converting to dict")
                if isinstance(loaded_obj, (list, tuple)):
                    loaded_obj = {f'model_{i}': m for i, m in enumerate(loaded_obj)}
                else:
                    loaded_obj = {'model_0': loaded_obj}
            
            # Set the attribute
            setattr(model, attr_name, loaded_obj)
            logger.info(
                "Loaded component %s (type=%s, has_predict_proba=%s)",
                attr_name,
                type(loaded_obj).__name__,
                hasattr(loaded_obj, "predict_proba") if not isinstance(loaded_obj, dict)
                else any(hasattr(m, "predict_proba") for m in loaded_obj.values()) if loaded_obj else False
            )
            
            # If this is the meta_learner, also set it as final_model for backward compatibility
            if attr_name == 'meta_learner':
                model.final_model = loaded_obj
                logger.info("Set final_model to meta_learner")
    
    except Exception as e:
        logger.exception("Error loading model component: %s", e)
        logger.error("Error details: %s", str(e))
        if hasattr(e, '__traceback__'):
            import traceback
            logger.error(traceback.format_exc())
        raise

    # Load metadata
    version_file = model_dir / "version_info.json"
    feature_names_file = model_dir / "feature_names.json"
    
    if version_file.exists():
        try:
            version_info = _safe_load(str(version_file))
            model.model_version = version_info.get("version_name") or version_info.get("version", "unknown")
            logger.info("Loaded model version: %s", model.model_version)
        except Exception as e:
            logger.error("Failed to load version info: %s", e)
            model.model_version = "unknown"
    
    if feature_names_file.exists():
        try:
            model.feature_names = _safe_load(str(feature_names_file))
            logger.debug("Loaded feature names: %s", model.feature_names)
        except Exception as e:
            logger.error("Failed to load feature names: %s", e)

    # Verify all required components were loaded
    for attr in model_files.values():
        if getattr(model, attr, None) is None:
            logger.warning("Model component %s is None after loading", attr)
    
    # Verify meta_learner has predict_proba
    if not hasattr(model.meta_learner, 'predict_proba'):
        logger.error("meta_learner is missing predict_proba method")
        logger.error("meta_learner type: %s", type(model.meta_learner))
        logger.error("meta_learner dir: %s", dir(model.meta_learner))
        raise AttributeError("meta_learner is missing required predict_proba method")
        
    logger.info("Successfully loaded model version: %s", model.model_version)
    return model

def load_ml_model():
    """
    Public loader. Returns:
    - None when called from API process (APP_PROCESS_ROLE=api)
    - stub model when ML is explicitly disabled (DISABLE_ML=1)
    - cached optimized model when available
    - mock model on loading failure (safe fallback)
    """
    global _model_singleton
    
    process_role = os.getenv("APP_PROCESS_ROLE", "").lower()
    
    # API process should never load any model
    if process_role == "api":
        logger.debug("API process detected - returning None for model")
        return None

    # Check if ML is disabled for this process
    if _ml_disabled():
        logger.warning("ML is disabled in this process - returning stub model")
        return _get_stub_model()

    # Return cached model if available
    if _model_singleton is not None:
        logger.debug("Returning cached model instance")
        return _model_singleton

    # Try to load the optimized model
    try:
        logger.info("Loading optimized model...")
        _model_singleton = _get_optimized_model()
        logger.info("Successfully loaded model version: %s", 
                   getattr(_model_singleton, 'model_version', 'unknown'))
        return _model_singleton
    except Exception as e:
        logger.error("Failed to load optimized model: %s", str(e), exc_info=True)
        logger.warning("Falling back to mock model")
        _model_singleton = _get_mock_model()
        return _model_singleton