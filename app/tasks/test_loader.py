import os
import logging
from app.ml_loader import load_ml_model

logger = logging.getLogger(__name__)

def load_it():
    """
    This function will run INSIDE the worker process.
    It loads the ML model and returns a small string
    so I can see in the worker logs which model version loaded.
    """
    m = load_ml_model()
    return f"WORKER: model_version={getattr(m, 'model_version', None)}"
