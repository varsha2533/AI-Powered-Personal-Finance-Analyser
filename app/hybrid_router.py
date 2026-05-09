"""
FastAPI Router for Hybrid Anomaly Detection and Explainability

This router provides endpoints that combine:
- Stacking Ensemble for high-precision anomaly detection
- AutoEncoder for explainability with SHAP/LIME
"""

from fastapi import APIRouter, HTTPException, Depends, status
from sqlalchemy.orm import Session
from typing import Dict, Any, List
import logging

from app.db import get_db
from app.models import Transaction
from app.hybrid_service import get_hybrid_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/hybrid", tags=["Hybrid Detection & Explainability"])

@router.post("/detect-anomaly")
async def detect_anomaly(
    transaction_id: int,
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """
    Detect anomaly using Stacking Ensemble
    
    Args:
        transaction_id: ID of the transaction to analyze
        db: Database session
        
    Returns:
        Dictionary with detection results
    """
    try:
        logger.info(f"Detecting anomaly for transaction {transaction_id}")
        
        # Get transaction from database
        transaction = db.query(Transaction).filter(Transaction.id == transaction_id).first()
        if not transaction:
            raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")
        
        # Convert to dictionary
        transaction_data = {
            'id': transaction.id,
            'user_id': transaction.user_id,
            'amount': transaction.amount,
            'category': transaction.category,
            'timestamp': transaction.timestamp.isoformat()
        }
        
        # Get hybrid service
        hybrid_service = get_hybrid_service()
        
        # Detect anomaly
        result = hybrid_service.detect_anomaly(transaction_data, db)
        
        return {
            "status": "success",
            "message": f"Anomaly detection completed for transaction {transaction_id}",
            "result": result
        }
        
    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/explain-anomaly")
async def explain_anomaly(
    transaction_id: int,
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """
    Generate explanations using AutoEncoder
    
    Args:
        transaction_id: ID of the transaction to explain
        db: Database session
        
    Returns:
        Dictionary with explanation results
    """
    try:
        logger.info(f"Generating explanations for transaction {transaction_id}")
        
        # Get transaction from database
        transaction = db.query(Transaction).filter(Transaction.id == transaction_id).first()
        if not transaction:
            raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")
        
        # Convert to dictionary
        transaction_data = {
            'id': transaction.id,
            'user_id': transaction.user_id,
            'amount': transaction.amount,
            'category': transaction.category,
            'timestamp': transaction.timestamp.isoformat()
        }
        
        # Get hybrid service
        hybrid_service = get_hybrid_service()
        
        # Generate explanations
        result = hybrid_service.explain_anomaly(transaction_data, db)
        
        return {
            "status": "success",
            "message": f"Explanations generated for transaction {transaction_id}",
            "result": result
        }
        
    except Exception as e:
        logger.error(f"Explanation generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/process-transaction")
async def process_transaction(
    transaction_id: int,
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """
    Complete transaction processing: detection + explanation
    
    Args:
        transaction_id: ID of the transaction to process
        db: Database session
        
    Returns:
        Dictionary with complete results
    """
    try:
        logger.info(f"Processing transaction {transaction_id}")
        
        # Get transaction from database
        transaction = db.query(Transaction).filter(Transaction.id == transaction_id).first()
        if not transaction:
            raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")
        
        # Convert to dictionary
        transaction_data = {
            'id': transaction.id,
            'user_id': transaction.user_id,
            'amount': transaction.amount,
            'category': transaction.category,
            'timestamp': transaction.timestamp.isoformat()
        }
        
        # Get hybrid service
        hybrid_service = get_hybrid_service()
        
        # Process transaction (detection + explanation)
        result = hybrid_service.process_transaction(transaction_data, db)
        
        return {
            "status": "success",
            "message": f"Transaction {transaction_id} processed successfully",
            "result": result
        }
        
    except Exception as e:
        logger.error(f"Transaction processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/status")
async def get_hybrid_status() -> Dict[str, Any]:
    """
    Get hybrid service status and model information
    
    Returns:
        Dictionary with service status
    """
    try:
        hybrid_service = get_hybrid_service()
        
        return {
            "status": "operational",
            "service": "Hybrid Anomaly Detection & Explainability",
            "models": {
                "detection_model": "StackingEnsemble",
                "explanation_model": "AutoEncoder",
                "detection_performance": hybrid_service.stacking_config
            },
            "features": {
                "feature_count": len(hybrid_service.feature_names),
                "feature_names": hybrid_service.feature_names[:5] + ["..."] if len(hybrid_service.feature_names) > 5 else hybrid_service.feature_names
            },
            "capabilities": [
                "High-precision anomaly detection using Stacking Ensemble",
                "SHAP explanations for global feature importance",
                "LIME explanations for instance-level interpretability",
                "Database storage of anomalies and explanations",
                "Complete transaction processing pipeline"
            ]
        }
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return {
            "status": "error",
            "error": str(e)
        }

@router.post("/batch-process")
async def batch_process_transactions(
    transaction_ids: List[int],
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """
    Process multiple transactions in batch
    
    Args:
        transaction_ids: List of transaction IDs to process
        db: Database session
        
    Returns:
        Dictionary with batch processing results
    """
    try:
        logger.info(f"Batch processing {len(transaction_ids)} transactions")
        
        # Get hybrid service
        hybrid_service = get_hybrid_service()
        
        results = []
        successful = 0
        failed = 0
        
        for transaction_id in transaction_ids:
            try:
                # Get transaction from database
                transaction = db.query(Transaction).filter(Transaction.id == transaction_id).first()
                if not transaction:
                    results.append({
                        "transaction_id": transaction_id,
                        "status": "failed",
                        "error": "Transaction not found"
                    })
                    failed += 1
                    continue
                
                # Convert to dictionary
                transaction_data = {
                    'id': transaction.id,
                    'user_id': transaction.user_id,
                    'amount': transaction.amount,
                    'category': transaction.category,
                    'timestamp': transaction.timestamp.isoformat()
                }
                
                # Process transaction
                result = hybrid_service.process_transaction(transaction_data, db)
                results.append({
                    "transaction_id": transaction_id,
                    "status": "success",
                    "result": result
                })
                successful += 1
                
            except Exception as e:
                logger.error(f"Failed to process transaction {transaction_id}: {e}")
                results.append({
                    "transaction_id": transaction_id,
                    "status": "failed",
                    "error": str(e)
                })
                failed += 1
        
        return {
            "status": "completed",
            "message": f"Batch processing completed: {successful} successful, {failed} failed",
            "summary": {
                "total_transactions": len(transaction_ids),
                "successful": successful,
                "failed": failed
            },
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Batch processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
