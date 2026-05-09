import os
from dotenv import load_dotenv

# Load environment variables from .env file first
load_dotenv()

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

from app import crud, schemas
from app.ml.nlp_explainer import generate_nlp_explanation_from_importances
from app.db import SessionLocal
from app.utils.monitoring import get_process_memory_mb
from app.config import settings  # noqa: F401
from app.ml.shap_explainer import compute_shap_explanation

# ------------------------------------------------------------------------------
# Thresholds from your model report
# ------------------------------------------------------------------------------
T_AUTO_BLOCK = 0.6600  # High precision tier
T_REVIEW = 0.4567      # High recall review tier

# Resolve model path relative to project root
MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "models"
    / "anomaly_detection_model.pkl"
).resolve()

# Configure logging if not already configured
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

logger = logging.getLogger(__name__)

# Log model loading attempt
logger.info("[ML] Attempting to load ensemble model from: %s", MODEL_PATH)
logger.info("[ML] Current working directory: %s", os.getcwd())
logger.info("[ML] Model exists: %s", MODEL_PATH.exists())

try:
    ensemble_model = joblib.load(MODEL_PATH)
    logger.info(
        "[ML] Successfully loaded ensemble model (type: %s) from: %s",
        type(ensemble_model).__name__,
        MODEL_PATH,
    )
except FileNotFoundError:
    logger.critical(
        "[ML] CRITICAL: Model file not found at %s. Current directory: %s",
        MODEL_PATH,
        os.getcwd(),
    )
    raise
except Exception as e:
    logger.error(
        "[ML] Failed to load ensemble model from %s: %s",
        MODEL_PATH,
        str(e),
        exc_info=True,
    )
    raise

# Flag to control ML in this process
ML_DISABLED = os.getenv("DISABLE_ML", "0").lower() in ("1", "true", "yes")

# ------------------------------------------------------------------------------
# Helper: NLP explanation
# ------------------------------------------------------------------------------


def build_nl_explanation_from_shap(
    tx_payload: dict,
    prediction_result: dict,
    shap_expl: dict,
) -> str:
    """
    Generate a natural language explanation based on 'top_features'-style data.
    """
    try:
        explanation_data = {
            "type": shap_expl.get("type", "shap_feature_importance"),
            "model_version": prediction_result.get("model_version", "ensemble_model_v1"),
            "threshold": float(prediction_result.get("threshold", 0.5)),
            "top_features": shap_expl.get("top_features", []),
            "raw_shap_values": shap_expl.get("raw_shap_values", []),
        }

        tx_data = tx_payload.copy()
        if "probability" not in tx_data:
            tx_data["probability"] = prediction_result.get("probability")

        return generate_nlp_explanation_from_importances(tx_data, explanation_data)

    except Exception as e:
        logger.error(
            "Error generating natural language explanation: %s", e, exc_info=True
        )
        return (
            "This transaction was flagged as potentially unusual based on the model's "
            "analysis. The system identified certain transaction characteristics that "
            "deviate from typical patterns."
        )


# ------------------------------------------------------------------------------
# Core background job
# ------------------------------------------------------------------------------


async def background_score_and_persist(transaction_id: int, user_id: int) -> None:
    """
    Score a transaction using the ensemble model and persist anomaly + explanation.

    Flow:
      1. Fetch transaction from DB
      2. Build a single-row DataFrame for the model
      3. Get P(anomaly) from ensemble_model.predict_proba
      4. Apply dual thresholds (AUTO_BLOCK / HUMAN_REVIEW / NORMAL)
      5. Build SHAP + NLP explanation for ALL transactions
      6. For anomalies → store anomaly + explanation in DB
    """

    if ML_DISABLED:
        logger.info(
            "[background_job] ML_DISABLED detected -> skipping ML processing for tx=%s",
            transaction_id,
        )
        return

    db = SessionLocal()
    try:
        # 1. Load transaction
        tx = crud.get_transaction_by_id(db, transaction_id)
        if not tx or tx.user_id != user_id:
            logger.warning(
                "[background_job] Transaction %s not found or access denied (user_id=%s)",
                transaction_id,
                user_id,
            )
            return

        tx_time = tx.timestamp or datetime.utcnow()

        # Payload for NLP + logging
        tx_payload: Dict[str, Any] = {
            "transaction_id": tx.id,
            "user_id": tx.user_id,
            "amount": float(tx.amount),
            "category": tx.category,
            "timestamp": tx_time.isoformat(),
        }

        # 2. Build model input row
        row = {
            "amount": float(tx.amount),
            "category": tx.category,
            "timestamp": tx_time,
            "user_id": tx.user_id,
        }

        X = pd.DataFrame([row])

        # 3. Run prediction
        try:
            proba = float(ensemble_model.predict_proba(X)[0][1])  # P(anomaly)
        except Exception as e:
            logger.error(
                "[background_job] Error during model.predict_proba for tx=%s: %s. "
                "Check that the input columns match training.",
                transaction_id,
                e,
                exc_info=True,
            )
            return

        # 4. Dual threshold logic
        if proba >= T_AUTO_BLOCK:
            is_anomaly = True
            action_type = "AUTO_BLOCK"
            threshold_used = T_AUTO_BLOCK
        elif proba >= T_REVIEW:
            is_anomaly = True
            action_type = "HUMAN_REVIEW"
            threshold_used = T_REVIEW
        else:
            is_anomaly = False
            action_type = "NORMAL"
            # Use T_REVIEW as the threshold for normal transactions to maintain consistency
            threshold_used = T_REVIEW

        prediction = {
            "is_anomaly": is_anomaly,
            "probability": proba,
            "threshold": threshold_used,
            "model_version": "ensemble_stacking_v1",
            "action_type": action_type,
        }

        logger.info(
            "[ML] tx=%s user=%s → prob=%.4f action=%s",
            transaction_id,
            user_id,
            proba,
            action_type,
        )

        # 5. Always build SHAP + NLP explanation (for all transactions)
        explanations: Dict[str, Any] = {}
        nl_text = ""
        try:
            logger.info(
                "[ML] Computing SHAP explanation for tx=%s (action=%s, is_anomaly=%s)",
                transaction_id,
                action_type,
                is_anomaly,
            )
            
            # Compute SHAP explanation
            shap_expl = compute_shap_explanation(ensemble_model, X)
            
            # Add prediction metadata to the SHAP explanation
            shap_expl.update({
                "probability": proba,
                "threshold": threshold_used,
                "is_anomaly": is_anomaly,
                "action_type": action_type,
            })

            logger.info(
                "[ML] Generating NLP explanation for tx=%s (is_anomaly=%s, action=%s)",
                transaction_id,
                is_anomaly,
                action_type,
            )
            
            # Build NLP explanation with all necessary metadata
            nl_text = build_nl_explanation_from_shap(
                tx_payload=tx_payload,
                prediction_result={
                    "is_anomaly": is_anomaly,
                    "probability": proba,
                    "threshold": threshold_used,
                    "model_version": "ensemble_stacking_v1",
                    "action_type": action_type,
                },
                shap_expl=shap_expl,
            )

            explanations["shap"] = shap_expl
            explanations["nlp"] = {
                "text": nl_text,
                "model": "EnsembleModel",
                "version": "v1",
            }

            mem_usage = get_process_memory_mb()
            logger.info(
                "[ML] SHAP+NLP explanation built for tx=%s (action=%s). Memory usage: %.1fMB",
                transaction_id,
                action_type,
                mem_usage,
            )

        except Exception as e:
            logger.warning(
                "[ML] Failed to build explanation for tx=%s (action=%s): %s",
                transaction_id,
                action_type,
                e,
                exc_info=True,
            )
            nl_text = (
                "This transaction was processed by the anomaly detection model. "
                "However, the detailed feature-level explanation could not be generated."
            )
            explanations = {
                "type": "shap_feature_importance",
                "model_version": prediction.get("model_version", "ensemble_model_v1"),
                "top_features": [],
                "raw_shap_values": [],
                "error": str(e),
            }

        # 6. Persist explanation for ALL transactions (normal + anomaly)
        try:
            # Start with the SHAP explanation data or an empty dict
            explanation_data = explanations.get("shap", {})
            
            # Ensure all required fields are present in the explanation data
            explanation_data.update({
                "probability": proba,
                "threshold": threshold_used,  # This will be the actual threshold used (T_REVIEW or T_AUTO_BLOCK)
                "is_anomaly": is_anomaly,
                "action_type": action_type,
                "model_version": "ensemble_stacking_v1",
                "type": "shap_feature_importance",
            })
            
            # Log the explanation data for debugging
            logger.info(
                "[DB] Preparing to save explanation for tx=%s: is_anomaly=%s, action=%s, prob=%.3f, threshold=%.3f",
                transaction_id,
                is_anomaly,
                action_type,
                proba,
                threshold_used,
            )

            # Create the explanation record
            exp_row = crud.create_explanation(
                db=db,
                explanation=schemas.ExplanationCreate(
                    transaction_id=transaction_id,
                    model_type=prediction["model_version"],
                    explanation_data=explanation_data,
                    natural_language_explanation=nl_text,
                    source="anomaly_detection",
                ),
                user_id=user_id,
            )
            
            logger.info(
                "[DB] Saved explanation row %s for transaction %s (is_anomaly=%s, action=%s)",
                exp_row.id,
                transaction_id,
                is_anomaly,
                action_type,
            )
            
        except Exception as e:
            logger.error(
                "[DB] Failed to save explanation row for tx=%s: %s",
                transaction_id,
                e,
                exc_info=True,
            )
            db.rollback()

        # 7. If NOT anomaly → stop here (we still keep the explanation)
        if not is_anomaly:
            db.commit()  # Commit the explanation we just saved
            logger.info(
                "[ML] Transaction %s classified as NORMAL (P=%.3f). Explanation stored, no anomaly record created.",
                transaction_id,
                proba,
            )
            return

        # 8. For anomalies, also create anomaly record
        try:
            anomaly = crud.create_anomaly(
                db=db,
                anomaly=schemas.AnomalyCreate(
                    transaction_id=transaction_id,
                    anomaly_score=float(proba),
                    description=f"Anomaly detected [{action_type}] (score={proba:.3f})",
                    explanation=json.dumps(explanations, default=str),
                ),
                user_id=user_id,
            )

            logger.info(
                "[DB] Created anomaly record %s for transaction %s (action=%s)",
                anomaly.id,
                transaction_id,
                action_type,
            )

        except Exception as e:
            logger.error(
                "[DB] Error while creating anomaly/explanation for tx=%s: %s",
                transaction_id,
                e,
                exc_info=True,
            )
            db.rollback()
            raise

    except Exception as e:
        logger.error(
            "[background_job] Unexpected error for tx=%s: %s",
            transaction_id,
            e,
            exc_info=True,
        )
        raise
    finally:
        db.close()