#!/usr/bin/env python3
"""
ML Retraining Service for AI Personal Finance Analyzer

This service handles the complete model retraining pipeline including:
1. Data preparation and generation
2. Model training with the latest data
3. Model versioning and performance tracking
4. Safe model deployment
"""

import os
import sys
import logging
import subprocess
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# ML and data processing
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Database
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import Transaction, Anomaly

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLRetrainService:
    """Service for handling complete ML model retraining pipeline"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.retrain_log_dir = self.models_dir / "retrain_logs"
        self.retrain_log_dir.mkdir(exist_ok=True)
        
    def generate_new_dataset(self) -> Dict[str, Any]:
        """Step 1: Generate new transaction dataset"""
        logger.info("🔄 Step 1: Generating new transaction dataset...")
        
        try:
            # Run the transaction data generation script
            result = subprocess.run([
                sys.executable, "generate_transaction_data.py"
            ], capture_output=True, text=True, cwd=project_root)
            
            if result.returncode != 0:
                raise RuntimeError(f"Data generation failed: {result.stderr}")
            
            logger.info("✅ New dataset generated successfully")
            
            # Load the generated data to verify
            with open(project_root / "transaction_data.json", 'r') as f:
                data = json.load(f)
            
            return {
                "status": "success",
                "transactions_count": len(data.get('transactions', [])),
                "anomalies_count": len(data.get('anomalies', [])),
                "message": "New dataset generated successfully"
            }
            
        except Exception as e:
            logger.error(f"❌ Dataset generation failed: {e}")
            return {
                "status": "error",
                "message": f"Dataset generation failed: {str(e)}"
            }
    
    def prepare_training_data(self) -> Dict[str, Any]:
        """Step 2: Prepare training data from database"""
        logger.info("🔄 Step 2: Preparing training data from database...")
        
        try:
            # Load data from PostgreSQL
            db = next(get_db())
            
            # Load transactions
            transactions = db.query(Transaction).all()
            logger.info(f"Loaded {len(transactions)} transactions from database")
            
            # Load anomaly labels
            anomalies = db.query(Anomaly).all()
            anomaly_dict = {a.transaction_id: True for a in anomalies}
            
            # Convert to DataFrame
            df = pd.DataFrame([
                {
                    'id': t.id, 'user_id': t.user_id, 'amount': t.amount,
                    'category': t.category, 'timestamp': t.timestamp
                }
                for t in transactions
            ])
            
            # Add anomaly label
            df['label_is_anomaly'] = df['id'].map(anomaly_dict).fillna(False)
            
            # Save prepared data
            prepared_data_path = project_root / "data" / "prepared_training_data.csv"
            prepared_data_path.parent.mkdir(exist_ok=True)
            df.to_csv(prepared_data_path, index=False)
            
            logger.info(f"✅ Training data prepared: {len(df)} samples, {df['label_is_anomaly'].sum()} anomalies")
            
            return {
                "status": "success",
                "samples_count": len(df),
                "anomalies_count": int(df['label_is_anomaly'].sum()),
                "anomaly_rate": float(df['label_is_anomaly'].mean()),
                "data_path": str(prepared_data_path)
            }
            
        except Exception as e:
            logger.error(f"❌ Data preparation failed: {e}")
            return {
                "status": "error",
                "message": f"Data preparation failed: {str(e)}"
            }
    
    def execute_model_training(self) -> Dict[str, Any]:
        """Step 3: Execute the complete model training pipeline"""
        logger.info("🔄 Step 3: Executing model training pipeline...")
        
        try:
            # Run the retraining script for 25-feature models
            result = subprocess.run([
                sys.executable, "retrain_25_feature_models.py"
            ], capture_output=True, text=True, cwd=project_root)
            
            if result.returncode != 0:
                raise RuntimeError(f"Model training failed: {result.stderr}")
            
            logger.info("✅ Model training completed successfully")
            
            return {
                "status": "success",
                "message": "Model training completed successfully",
                "training_output": result.stdout
            }
            
        except Exception as e:
            logger.error(f"❌ Model training failed: {e}")
            return {
                "status": "error",
                "message": f"Model training failed: {str(e)}"
            }
    
    def save_new_model_version(self) -> Dict[str, Any]:
        """Step 4: Save the current production model as a new version"""
        logger.info("🔄 Step 4: Saving new model version...")
        
        try:
            # Create version directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            version_dir = self.models_dir / f"retrained_v{timestamp}"
            version_dir.mkdir(exist_ok=True)
            
            # Copy the newly trained models from the current production model directory (threshold 0.51)
            source_models = [
                "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812/meta_learner.pkl",
                "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812/base_models.pkl",
                "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812/balanced_models.pkl",
                "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812/feature_names.json",
                "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812/scaler.pkl",
                "models/phase4_retrained_training_data/v3_retrained_training_data_20250903_144812/label_encoders.pkl"
            ]
            
            copied_models = []
            for source_path in source_models:
                source_file = Path(source_path)
                if source_file.exists():
                    dest_file = version_dir / source_file.name
                    shutil.copy2(source_file, dest_file)
                    copied_models.append(source_file.name)
                    logger.info(f"Copied {source_file.name} to version {timestamp}")
            
            # Create version metadata
            version_metadata = {
                "version": f"v{timestamp}",
                "created_at": datetime.now().isoformat(),
                "models": copied_models,
                "training_data_info": self._get_training_data_info(),
                "performance_metrics": self._get_performance_metrics()
            }
            
            # Save version metadata
            with open(version_dir / "version_metadata.json", 'w') as f:
                json.dump(version_metadata, f, indent=2)
            
            # Update latest version pointer
            latest_version_file = self.models_dir / "latest_version.txt"
            with open(latest_version_file, 'w') as f:
                f.write(f"v{timestamp}")
            
            logger.info(f"✅ Current production model versioned as: v{timestamp}")
            
            return {
                "status": "success",
                "version": f"v{timestamp}",
                "version_dir": str(version_dir),
                "models_copied": copied_models,
                "metadata": version_metadata
            }
            
        except Exception as e:
            logger.error(f"❌ Model versioning failed: {e}")
            return {
                "status": "error",
                "message": f"Model versioning failed: {str(e)}"
            }
    
    def _get_training_data_info(self) -> Dict[str, Any]:
        """Get information about the training data used"""
        try:
            db = next(get_db())
            transactions_count = db.query(Transaction).count()
            anomalies_count = db.query(Anomaly).count()
            
            return {
                "total_transactions": transactions_count,
                "total_anomalies": anomalies_count,
                "anomaly_rate": anomalies_count / transactions_count if transactions_count > 0 else 0
            }
        except Exception:
            return {"error": "Could not retrieve training data info"}
    
    def _get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics from the latest training run"""
        try:
            # Look for the latest training report
            reports_dir = Path("reports")
            if reports_dir.exists():
                report_files = list(reports_dir.glob("*retrain*report*.json"))
                if report_files:
                    latest_report = max(report_files, key=lambda x: x.stat().st_mtime)
                    with open(latest_report, 'r') as f:
                        report_data = json.load(f)
                    return report_data.get("final_metrics", {})
            
            return {"message": "Performance metrics not available"}
        except Exception:
            return {"error": "Could not retrieve performance metrics"}
    
    def execute_complete_retraining(self) -> Dict[str, Any]:
        """Execute the complete retraining pipeline"""
        logger.info("🚀 Starting complete ML model retraining pipeline...")
        
        start_time = datetime.now()
        pipeline_results = {}
        
        try:
            # Step 1: Generate new dataset
            dataset_result = self.generate_new_dataset()
            pipeline_results["dataset_generation"] = dataset_result
            
            if dataset_result["status"] == "error":
                raise RuntimeError(f"Dataset generation failed: {dataset_result['message']}")
            
            # Step 2: Prepare training data
            data_prep_result = self.prepare_training_data()
            pipeline_results["data_preparation"] = data_prep_result
            
            if data_prep_result["status"] == "error":
                raise RuntimeError(f"Data preparation failed: {data_prep_result['message']}")
            
            # Step 3: Execute model training
            training_result = self.execute_model_training()
            pipeline_results["model_training"] = training_result
            
            if training_result["status"] == "error":
                raise RuntimeError(f"Model training failed: {training_result['message']}")
            
            # Step 4: Save new model version
            version_result = self.save_new_model_version()
            pipeline_results["model_versioning"] = version_result
            
            if version_result["status"] == "error":
                raise RuntimeError(f"Model versioning failed: {version_result['message']}")
            
            # Calculate total execution time
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            # Create comprehensive result
            final_result = {
                "status": "success",
                "execution_time_seconds": execution_time,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "pipeline_results": pipeline_results,
                "new_model_version": version_result.get("version"),
                "message": "Complete retraining pipeline executed successfully"
            }
            
            # Save retraining log
            log_file = self.retrain_log_dir / f"retrain_log_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
            with open(log_file, 'w') as f:
                json.dump(final_result, f, indent=2)
            
            logger.info(f"🎉 Complete retraining pipeline completed in {execution_time:.2f} seconds")
            return final_result
            
        except Exception as e:
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            error_result = {
                "status": "error",
                "execution_time_seconds": execution_time,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "error": str(e),
                "pipeline_results": pipeline_results,
                "message": f"Retraining pipeline failed: {str(e)}"
            }
            
            # Save error log
            log_file = self.retrain_log_dir / f"retrain_error_log_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
            with open(log_file, 'w') as f:
                json.dump(error_result, f, indent=2)
            
            logger.error(f"❌ Retraining pipeline failed after {execution_time:.2f} seconds: {e}")
            return error_result
