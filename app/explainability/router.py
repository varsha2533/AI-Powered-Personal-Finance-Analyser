"""
API Router for Explainability Endpoints

This module provides REST API endpoints for SHAP explanations and feature analysis for anomaly detection models.
"""
import os
import sys
import logging
from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from typing import Dict, Any, Optional, List
from pydantic import BaseModel

# Configure logging
logger = logging.getLogger(__name__)

# Import database and CRUD operations
from app.db import get_db
from app import schemas
from app.api_routes import get_current_user
from app.models import Transaction, Explanation

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Read environment variables
DISABLE_ML = os.getenv("DISABLE_ML", "0").lower() in ("1", "true", "yes")
APP_DISABLE_MODEL_IN_API = os.getenv("APP_DISABLE_MODEL_IN_API", "0").lower() in ("1", "true", "yes")

# Log ML configuration
if DISABLE_ML or APP_DISABLE_MODEL_IN_API:
    logger.warning("[ML_CONFIG] ML is disabled - using demo mode for explainability")
    logger.warning(f"[ML_CONFIG] DISABLE_ML={DISABLE_ML}, APP_DISABLE_MODEL_IN_API={APP_DISABLE_MODEL_IN_API}")
else:
    logger.info("[ML_CONFIG] ML is ENABLED - using full explainability features")

# Lazy loading for services to prevent macOS fork crashes
_explainability_service = None
_lime_service = None

def get_anomaly_utils():
    """Lazy import of anomaly utils to prevent macOS fork crashes."""
    utils = importlib.import_module("app.anomaly.utils")
    return utils.preprocess_transactions, utils.extract_features

def get_ml_modules():
    """Lazy import of ML modules to prevent macOS fork crashes."""
    joblib = importlib.import_module("joblib")
    numpy = importlib.import_module("numpy")
    return joblib, numpy

def get_explainability_service():
    """Get or create the explainability service instance."""
    global _explainability_service
    if _explainability_service is None:
        try:
            from app.explainability_service import ExplainabilityService
            _explainability_service = ExplainabilityService()
        except Exception as e:
            logger.error(f"[ML] Failed to initialize ExplainabilityService: {e}")
            _explainability_service = None
    return _explainability_service

def get_lime_service():
    """Get or create the LIME service instance."""
    global _lime_service
    if _lime_service is None:
        try:
            from app.explainability.lime_service import LimeService
            _lime_service = LimeService()
        except Exception as e:
            logger.error(f"[ML] Failed to initialize LimeService: {e}")
            _lime_service = None
    return _lime_service

# Create the router instance
router = APIRouter(prefix="/explainability", tags=["Explainability"])

# Import heavy ML modules only if ML is not disabled
if not (DISABLE_ML or APP_DISABLE_MODEL_IN_API):
    try:
        import importlib
        import pandas as pd
        from pathlib import Path
        from app.ml_loader import load_ml_model, ML_DISABLED
    except ImportError as e:
        logger.error(f"[ML] Failed to import ML modules: {e}")
        DISABLE_ML = True
        APP_DISABLE_MODEL_IN_API = True
else:
    # Only import heavy modules if ML is NOT disabled
    import importlib
    import pandas as pd
    from pathlib import Path
    
    from app.db import get_db
    from pydantic import BaseModel
    from app import schemas
    from app.api_routes import get_current_user
    from app.models import Transaction, Explanation
    from app.ml_loader import load_ml_model, ML_DISABLED
    
    # Lazy loading for services to prevent macOS fork crashes
    _explainability_service = None
    _lime_service = None
    
    def get_anomaly_utils():
        """Lazy import of anomaly utils to prevent macOS fork crashes."""
        utils = importlib.import_module("app.anomaly.utils")
        return utils.preprocess_transactions, utils.extract_features
    
    def get_ml_modules():
        """Lazy import of ML modules to prevent macOS fork crashes."""
        joblib = importlib.import_module("joblib")
        numpy = importlib.import_module("numpy")
        return joblib, numpy
    
    def get_explainability_service():
        global _explainability_service
        if _explainability_service is None:
            from app.explainability_service import ExplainabilityService
            try:
                _explainability_service = ExplainabilityService()
            except Exception as e:
                logger.error(f"[startup] ExplainabilityService init failed: {e}")
                _explainability_service = None
        return _explainability_service
    
    def get_lime_service():
        global _lime_service
        if _lime_service is None:
            from app.explainability.lime_service import LimeService
            try:
                _lime_service = LimeService()
            except Exception as e:
                logger.error(f"[startup] LimeService init failed: {e}")
                _lime_service = None
        return _lime_service
    
    logger = logging.getLogger(__name__)
    
    # Feature flags (read once)
    _DISABLE = os.getenv("DISABLE_ML", "0") in ("1", "true", "True", "YES", "yes")
    _API_DISABLE = os.getenv("APP_DISABLE_MODEL_IN_API", "1") in ("1", "true", "True", "YES", "yes")
    
    router = APIRouter(prefix="/explainability", tags=["Explainability"])
    
    # ============ END ML SAFETY LOCK ============
    
    class NLExplainRequest(BaseModel):
        transaction_id: int
    
    def load_best_model():
        """Load the best trained model."""
        try:
            model_path = "models/best_model.joblib"
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            joblib, numpy = get_ml_modules()
            model_package = joblib.load(model_path)
            return model_package
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
    
    @router.get("/global-explanation")
    async def get_global_explanation(
        db: Session = Depends(get_db),
        max_samples: int = 100,
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Generate global SHAP explanation for the anomaly detection model.
        
        Args:
            max_samples: Maximum number of samples to use for explanation
            
        Returns:
            Dictionary with explanation results and file path
        """
        try:
            logger.info("Generating global SHAP explanation...")
            
            # Load model
            model_package = load_best_model()
            model = model_package['model']
            scaler = model_package['scaler']
            feature_names = model_package['feature_names']
            
            # Load data from database for current user only
            transactions = (
                db.query(Transaction)
                .filter(Transaction.user_id == current_user.id)
                .filter(Transaction.data_scope == "user")
                .limit(max_samples)
                .all()
            )
            if len(transactions) == 0:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"status": "error", "message": "No transactions found for current user"},
                )
            
            # Preprocess and extract features
            df = pd.DataFrame([
                {
                    'id': t.id,
                    'user_id': t.user_id,
                    'amount': t.amount,
                    'category': t.category,
                    'timestamp': t.timestamp
                }
                for t in transactions
            ])
            
            # Extract features using existing pipeline
            _, extract_features = get_anomaly_utils()
            _, numpy = get_ml_modules()
            features = extract_features(df)
            X = numpy.array(features)
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Generate global explanation
            svc = get_explainability_service()
            if svc is None:
                raise HTTPException(status_code=503, detail="Explainability service unavailable")
            result = svc.generate_shap_global_explanation(
                model, X_scaled, feature_names
            )
            
            if result["status"] != "success":
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
            return {
                "status": "success",
                "message": "Global SHAP explanation generated successfully",
                "file_path": result["file"],
                "shap_values_shape": result["shap_values_shape"],
                "feature_count": result["feature_count"],
                "samples_used": len(transactions)
            }
            
        except Exception as e:
            logger.error(f"Failed to generate global explanation: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/local-explanation/{transaction_id}")
    async def get_local_explanation(
        transaction_id: int,
        db: Session = Depends(get_db),
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Generate local SHAP explanation for a specific transaction.
        
        Args:
            transaction_id: ID of the transaction to explain
            
        Returns:
            Dictionary with explanation results and file paths
        """
        try:
            logger.info(f"Generating local SHAP explanation for transaction {transaction_id}...")
            
            # Load model
            model_package = load_best_model()
            model = model_package['model']
            scaler = model_package['scaler']
            feature_names = model_package['feature_names']
            
            # Get transaction for current user from database
            transaction = (
                db.query(Transaction)
                .filter(Transaction.user_id == current_user.id)
                .filter(Transaction.data_scope == "user")
                .filter(Transaction.id == transaction_id)
                .first()
            )
            if not transaction:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"status": "error", "message": f"Transaction {transaction_id} not found for current user"},
                )
            
            # Get context data (recent transactions for the same user)
            context_transactions = (
                db.query(Transaction)
                .filter(Transaction.user_id == current_user.id)
                .filter(Transaction.data_scope == "user")
                .order_by(Transaction.timestamp.desc())
                .limit(50)
                .all()
            )
            if len(context_transactions) == 0:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"status": "error", "message": "No transactions found for current user"},
                )
            
            # Convert to DataFrame
            df = pd.DataFrame([
                {
                    'id': t.id,
                    'user_id': t.user_id,
                    'amount': t.amount,
                    'category': t.category,
                    'timestamp': t.timestamp
                }
                for t in context_transactions
            ])
            
            # Extract features
            _, extract_features = get_anomaly_utils()
            _, numpy = get_ml_modules()
            features = extract_features(df)
            X = numpy.array(features)
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Find the index of our target transaction
            target_index = None
            for i, t in enumerate(context_transactions):
                if t.id == transaction_id:
                    target_index = i
                    break
            
            if target_index is None:
                raise HTTPException(status_code=404, detail="Target transaction not found in context")
            
            # Generate local explanation
            svc = get_explainability_service()
            if svc is None:
                raise HTTPException(status_code=503, detail="Explainability service unavailable")
            result = svc.generate_shap_local_explanation(
                model, X_scaled, target_index, feature_names
            )
            
            if result["status"] != "success":
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
            # Store SHAP explanation in database
            try:
                explanation_record = Explanation(
                    transaction_id=transaction_id,
                    user_id=current_user.id,
                    method="SHAP",
                    explanation_data={
                        "force_plot": result["force_plot"],
                        "waterfall_plot": result["waterfall_plot"],
                        "shap_values": result["shap_values"],
                        "feature_names": result["feature_names"],
                        "status": result["status"]
                    }
                )
                db.add(explanation_record)
                db.commit()
                db.refresh(explanation_record)
                
                logger.info(f"SHAP explanation stored in database with ID: {explanation_record.id}")
                
            except Exception as db_error:
                logger.error(f"Failed to store SHAP explanation in database: {db_error}")
                # Continue without failing the request, but log the error
                db.rollback()
            
            return {
                "status": "success",
                "message": f"Local SHAP explanation generated for transaction {transaction_id}",
                "transaction_id": transaction_id,
                "explanation_id": getattr(explanation_record, 'id', None),
                "force_plot": result["force_plot"],
                "waterfall_plot": result["waterfall_plot"],
                "shap_values": result["shap_values"],
                "feature_names": result["feature_names"]
            }
            
        except Exception as e:
            logger.error(f"Failed to generate local explanation: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/feature-analysis")
    async def get_feature_analysis(
        db: Session = Depends(get_db),
        max_samples: int = 200,
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Generate feature contribution analysis for the anomaly detection model.
        
        Args:
            max_samples: Maximum number of samples to use for analysis
            
        Returns:
            Dictionary with feature importance analysis
        """
        try:
            logger.info("Generating feature contribution analysis...")
            
            # Load model
            model_package = load_best_model()
            model = model_package['model']
            scaler = model_package['scaler']
            feature_names = model_package['feature_names']
            
            # Load data from database
            transactions = db.query(Transaction).filter(Transaction.data_scope == "user").limit(max_samples).all()
            
            if len(transactions) == 0:
                raise HTTPException(status_code=404, detail="No transactions found in database")
            
            # Preprocess and extract features
            df = pd.DataFrame([
                {
                    'id': t.id,
                    'user_id': t.user_id,
                    'amount': t.amount,
                    'category': t.category,
                    'timestamp': t.timestamp
                }
                for t in transactions
            ])
            
            # Extract features
            _, extract_features = get_anomaly_utils()
            _, numpy = get_ml_modules()
            features = extract_features(df)
            X = numpy.array(features)
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Generate feature analysis
            svc = get_explainability_service()
            if svc is None:
                raise HTTPException(status_code=503, detail="Explainability service unavailable")
            result = svc.feature_contribution_analysis(
                model, X_scaled, feature_names
            )
            
            if result["status"] != "success":
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
            return {
                "status": "success",
                "message": "Feature contribution analysis completed",
                "plot_file": result["plot_file"],
                "top_features": result["top_features"],
                "total_features": result["total_features"],
                "samples_used": len(transactions)
            }
            
        except Exception as e:
            logger.error(f"Failed to generate feature analysis: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/comprehensive-explanation")
    async def get_comprehensive_explanation(
        transaction_id: Optional[int] = None,
        db: Session = Depends(get_db),
        max_samples: int = 100,
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Generate comprehensive SHAP explanations including global and local analysis.
        
        Args:
            transaction_id: Optional transaction ID for local explanation
            max_samples: Maximum number of samples to use for global analysis
            
        Returns:
            Dictionary with comprehensive explanation results
        """
        try:
            logger.info("Generating comprehensive SHAP explanations...")
            
            # Load model
            model_package = load_best_model()
            model = model_package['model']
            scaler = model_package['scaler']
            feature_names = model_package['feature_names']
            
            # Load data from database
            transactions = db.query(Transaction).limit(max_samples).all()
            
            if len(transactions) == 0:
                raise HTTPException(status_code=404, detail="No transactions found in database")
            
            # Preprocess and extract features
            df = pd.DataFrame([
                {
                    'id': t.id,
                    'user_id': t.user_id,
                    'amount': t.amount,
                    'category': t.category,
                    'timestamp': t.timestamp
                }
                for t in transactions
            ])
            
            # Extract features
            _, extract_features = get_anomaly_utils()
            _, numpy = get_ml_modules()
            features = extract_features(df)
            X = numpy.array(features)
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Find instance index if transaction_id provided
            instance_index = None
            if transaction_id:
                for i, t in enumerate(transactions):
                    if t.id == transaction_id:
                        instance_index = i
                        break
            
            # Generate comprehensive explanation
            svc = get_explainability_service()
            if svc is None:
                raise HTTPException(status_code=503, detail="Explainability service unavailable")
            result = svc.generate_comprehensive_explanation(
                model, X_scaled, instance_index, feature_names
            )
            
            if result["status"] != "success":
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
            return {
                "status": "success",
                "message": "Comprehensive SHAP explanations generated",
                "timestamp": result["timestamp"],
                "dataset_shape": result["dataset_shape"],
                "global_explanation": result["global_explanation"],
                "feature_analysis": result["feature_analysis"],
                "local_explanation": result.get("local_explanation"),
                "samples_used": len(transactions)
            }
            
        except Exception as e:
            logger.error(f"Failed to generate comprehensive explanation: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/explanation-files/{filename}")
    async def get_explanation_file(filename: str):
        """
        Serve explanation plot files.
        
        Args:
            filename: Name of the plot file to serve
            
        Returns:
            File response with the plot image
        """
        try:
            file_path = Path("reports/explainability") / filename
            
            if not file_path.exists():
                raise HTTPException(status_code=404, detail=f"File {filename} not found")
            
            return FileResponse(
                path=str(file_path),
                media_type="image/png",
                filename=filename
            )
            
        except Exception as e:
            logger.error(f"Failed to serve file {filename}: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/lime-explanation/{transaction_id}")
    async def get_lime_explanation(
        transaction_id: int,
        db: Session = Depends(get_db),
        num_features: int = 10,
        num_samples: int = 5000,
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Generate LIME explanation for a specific transaction.
        
        Args:
            transaction_id: ID of the transaction to explain
            num_features: Number of top features to show
            num_samples: Number of samples for LIME explanation
            
        Returns:
            Dictionary with LIME explanation results and file path
        """
        try:
            logger.info(f"Generating LIME explanation for transaction {transaction_id}...")
            
            # Load model
            model_package = load_best_model()
            model = model_package['model']
            scaler = model_package['scaler']
            feature_names = model_package['feature_names']
            
            # Get transaction from database
            transaction = db.query(Transaction).filter(Transaction.data_scope == "user").filter(Transaction.id == transaction_id).first()
            
            if not transaction:
                raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")
            
            # Get context data (recent transactions for the same user)
            context_transactions = db.query(Transaction).filter(
                Transaction.user_id == transaction.user_id
            ).filter(Transaction.data_scope == "user").order_by(Transaction.timestamp.desc()).limit(50).all()
            
            if len(context_transactions) == 0:
                raise HTTPException(status_code=404, detail="No context transactions found")
            
            # Convert to DataFrame
            df = pd.DataFrame([
                {
                    'id': t.id,
                    'user_id': t.user_id,
                    'amount': t.amount,
                    'category': t.category,
                    'timestamp': t.timestamp
                }
                for t in context_transactions
            ])
            
            # Extract features
            _, extract_features = get_anomaly_utils()
            _, numpy = get_ml_modules()
            features = extract_features(df)
            X = numpy.array(features)
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Find the index of our target transaction
            target_index = None
            for i, t in enumerate(context_transactions):
                if t.id == transaction_id:
                    target_index = i
                    break
            
            if target_index is None:
                raise HTTPException(status_code=404, detail="Target transaction not found in context")
            
            # Generate LIME explanation
            svc = get_lime_service()
            if svc is None:
                raise HTTPException(status_code=503, detail="LIME service unavailable")
            result = svc.generate_lime_explanation(
                model, X_scaled, target_index, feature_names,
                class_names=['Normal', 'Anomaly'],
                num_features=num_features,
                num_samples=num_samples
            )
            
            if result["status"] not in ["success", "success_with_fallback"]:
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
            # Store LIME explanation in database
            try:
                explanation_record = Explanation(
                    transaction_id=transaction_id,
                    user_id=current_user.id,
                    method="LIME",
                    explanation_data={
                        "plot_file": result["plot_file"],
                        "explanation_data": result["explanation_data"],
                        "feature_names": result["feature_names"],
                        "class_names": result["class_names"],
                        "is_fallback": result.get("is_fallback", False),
                        "num_features": result["num_features"],
                        "num_samples": result["num_samples"],
                        "status": result["status"]
                    }
                )
                db.add(explanation_record)
                db.commit()
                db.refresh(explanation_record)
                
                logger.info(f"LIME explanation stored in database with ID: {explanation_record.id}")
                
            except Exception as db_error:
                logger.error(f"Failed to store LIME explanation in database: {db_error}")
                # Continue without failing the request, but log the error
                db.rollback()
            
            return {
                "status": "success",
                "message": f"LIME explanation generated for transaction {transaction_id}",
                "transaction_id": transaction_id,
                "explanation_id": getattr(explanation_record, 'id', None),
                "plot_file": result["plot_file"],
                "explanation_data": result["explanation_data"],
                "feature_names": result["feature_names"],
                "class_names": result["class_names"],
                "is_fallback": result.get("is_fallback", False),
                "num_features": result["num_features"],
                "num_samples": result["num_samples"]
            }
            
        except Exception as e:
            logger.error(f"Failed to generate LIME explanation: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/lime-multiple-explanations")
    async def get_multiple_lime_explanations(
        transaction_ids: str,  # Comma-separated list
        db: Session = Depends(get_db),
        num_features: int = 10,
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Generate LIME explanations for multiple transactions.
        
        Args:
            transaction_ids: Comma-separated list of transaction IDs
            num_features: Number of top features to show
            
        Returns:
            Dictionary with multiple LIME explanation results
        """
        try:
            # Parse transaction IDs
            try:
                transaction_id_list = [int(tid.strip()) for tid in transaction_ids.split(',')]
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid transaction IDs format")
            
            logger.info(f"Generating LIME explanations for {len(transaction_id_list)} transactions...")
            
            # Load model
            model_package = load_best_model()
            model = model_package['model']
            scaler = model_package['scaler']
            feature_names = model_package['feature_names']
            
            # Get all transactions for current user
            transactions = (
                db.query(Transaction)
                .filter(Transaction.user_id == current_user.id)
                .filter(Transaction.data_scope == "user")
                .filter(Transaction.id.in_(transaction_id_list))
                .all()
            )
            
            if len(transactions) != len(transaction_id_list):
                found_ids = {t.id for t in transactions}
                missing_ids = set(transaction_id_list) - found_ids
                raise HTTPException(status_code=404, detail=f"Transactions not found: {missing_ids}")
            
            # Group by user and get context data
            all_context_data = []
            instance_indices = []
            
            for transaction in transactions:
                # Get context for this user
                context_transactions = (
                    db.query(Transaction)
                    .filter(Transaction.user_id == current_user.id)
                    .filter(Transaction.data_scope == "user")
                    .order_by(Transaction.timestamp.desc())
                    .limit(50)
                    .all()
                )
                
                if len(context_transactions) > 0:
                    # Convert to DataFrame
                    df = pd.DataFrame([
                        {
                            'id': t.id,
                            'user_id': t.user_id,
                            'amount': t.amount,
                            'category': t.category,
                            'timestamp': t.timestamp
                        }
                        for t in context_transactions
                    ])
                    
                    # Extract features
                    features = extract_features(df)
                    X = np.array(features)
                    
                    # Scale features
                    X_scaled = scaler.transform(X)
                    
                    # Find target index
                    target_index = None
                    for i, t in enumerate(context_transactions):
                        if t.id == transaction.id:
                            target_index = i
                            break
                    
                    if target_index is not None:
                        all_context_data.append(X_scaled)
                        instance_indices.append(target_index)
            
            if not all_context_data:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"status": "error", "message": "No transactions found for current user"},
                )
            
            # Use the first context dataset (they should be similar)
            X_scaled = all_context_data[0]
            
            # Generate LIME explanations
            svc = get_lime_service()
            if svc is None:
                raise HTTPException(status_code=503, detail="LIME service unavailable")
            result = svc.generate_multiple_lime_explanations(
                model, X_scaled, instance_indices, feature_names,
                class_names=['Normal', 'Anomaly'],
                num_features=num_features
            )
            
            if result["status"] != "success":
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            
            return {
                "status": "success",
                "message": f"LIME explanations generated for {len(transaction_id_list)} transactions",
                "total_instances": result["total_instances"],
                "successful_explanations": result["successful_explanations"],
                "fallback_explanations": result["fallback_explanations"],
                "failed_explanations": result["failed_explanations"],
                "explanations": result["explanations"]
            }
            
        except Exception as e:
            logger.error(f"Failed to generate multiple LIME explanations: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/stored-explanations/{transaction_id}")
    async def get_stored_explanations(
        transaction_id: int,
        db: Session = Depends(get_db),
        current_user: schemas.UserInDB = Depends(get_current_user),
    ) -> Dict[str, Any]:
        """
        Retrieve stored explanations for a specific transaction.
        
        Args:
            transaction_id: ID of the transaction
            
        Returns:
            Dictionary with stored explanations
        """
        try:
            logger.info(f"Retrieving stored explanations for transaction {transaction_id}...")
            
            # Check if transaction exists for current user
            transaction = (
                db.query(Transaction)
                .filter(Transaction.user_id == current_user.id)
                .filter(Transaction.id == transaction_id)
                .first()
            )
            if not transaction:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"status": "error", "message": f"Transaction {transaction_id} not found for current user"},
                )
            
            # Get stored explanations
            explanations = (
                db.query(Explanation)
                .filter(Explanation.user_id == current_user.id)
                .filter(Explanation.transaction_id == transaction_id)
                .order_by(Explanation.created_at.desc())
                .all()
            )
            
            if not explanations:
                return {
                    "status": "success",
                    "message": f"No stored explanations found for transaction {transaction_id}",
                    "transaction_id": transaction_id,
                    "explanations": []
                }
            
            # Format explanations
            formatted_explanations = []
            for exp in explanations:
                formatted_explanations.append({
                    "id": exp.id,
                    "model_type": exp.model_type,
                    "source": getattr(exp, "source", "Template"),
                    "created_at": exp.created_at.isoformat(),
                    "explanation_data": exp.explanation_data
                })
            
            return {
                "status": "success",
                "message": f"Retrieved {len(explanations)} stored explanations for transaction {transaction_id}",
                "transaction_id": transaction_id,
                "explanations": formatted_explanations
            }
            
        except Exception as e:
            logger.error(f"Failed to retrieve stored explanations: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.delete("/cleanup")
    async def cleanup_explanation_files() -> Dict[str, Any]:
        """
        Clean up all generated explanation plot files.
        
        Returns:
            Dictionary with cleanup status
        """
        try:
            # Clean up both SHAP and LIME plots
            shap_svc = get_explainability_service()
            lime_svc = get_lime_service()
            shap_result = shap_svc.cleanup_plots() if shap_svc else None
            lime_result = lime_svc.cleanup_plots() if lime_svc else None
            
            total_files = (shap_result.get("files_removed", 0) + 
                          lime_result.get("files_removed", 0))
            
            if shap_result["status"] != "success" or lime_result["status"] != "success":
                raise HTTPException(status_code=500, detail="Failed to cleanup some files")
            
            return {
                "status": "success",
                "message": f"Cleaned up {total_files} plot files (SHAP + LIME)"
            }
            
        except Exception as e:
            logger.error(f"Failed to cleanup files: {e}")
            raise HTTPException(status_code=500, detail=str(e))
