import logging
import os
import sys
from typing import Any, Dict, List, Optional

# Configure logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)
logger.info("=== nlp_explainer module loading ===")

try:
    logger.info("Attempting to import gemini_service...")
    from app.services.gemini_service import gemini_service
    logger.info(f"Successfully imported gemini_service. is_configured={getattr(gemini_service, 'is_configured', 'N/A')}")
except ImportError as e:
    logger.error(f"Failed to import gemini_service: {e}")
    raise

except Exception as e:
    logger.error(f"Unexpected error importing gemini_service: {e}", exc_info=True)
    raise

logger.info("=== nlp_explainer module loaded successfully ===")


def _format_top_features(top_features: List[Dict[str, Any]]) -> str:
    """
    Turn top_features list into a human-readable phrase.
    Example: [{"name": "amount"}, {"name": "log_amount"}] -> "amount and log_amount"
    """
    names = [f.get("name", "") for f in top_features if f.get("name")]
    if not names:
        return "the transaction's amount, timing, and category"

    # Replace technical names with friendlier words where possible
    friendly = []
    for name in names:
        if name == "amount":
            friendly.append("the transaction amount")
        elif name == "log_amount":
            friendly.append("the size of the amount compared to typical values")
        elif name == "amount_squared":
            friendly.append("how unusually large the amount is")
        elif name == "amount_cubed":
            friendly.append("extreme high-value behavior")
        elif name == "hour":
            friendly.append("the time of day")
        elif name == "day_of_week":
            friendly.append("the day of the week")
        elif name == "is_weekend":
            friendly.append("whether it happened on a weekend")
        elif name == "day_of_month":
            friendly.append("which day of the month it happened")
        elif name == "month":
            friendly.append("the month of the transaction")
        else:
            # Category one-hots: Groceries, Travel, etc.
            friendly.append(name)
    if len(friendly) == 1:
        return friendly[0]
    elif len(friendly) == 2:
        return f"{friendly[0]} and {friendly[1]}"
    else:
        return ", ".join(friendly[:-1]) + f", and {friendly[-1]}"


def generate_nlp_explanation_from_importances(
    tx: Dict[str, Any],
    explanation_data: Dict[str, Any],
) -> str:
    """
    Generate a natural language explanation using either Gemini or fallback to template.
    
    Args:
        tx: Transaction data including amount, category, and timestamp
        explanation_data: Dictionary containing:
            - probability: float - The anomaly probability (0-1)
            - threshold: float - The threshold used for classification
            - is_anomaly: bool - Whether the transaction was classified as an anomaly
            - action_type: str - One of: NORMAL, HUMAN_REVIEW, AUTO_BLOCK
            - top_features: List[Dict] - Top contributing features
            - raw_shap_values: List[Dict] - Raw SHAP values for all features
    
    Returns:
        Human-readable explanation string
    """
    """
    Generate a natural language explanation using either Gemini or fallback to template.
    
    Args:
        tx: Transaction data including amount, category, and probability
        explanation_data: SHAP explanation data with top features and scores
        
    Returns:
        Human-readable explanation string
    """
    logger.info(
        "[NLP] Entering generate_nlp_explanation_from_importances. "
        "gemini_service.is_configured=%s", 
        getattr(gemini_service, 'is_configured', 'N/A')
    )
    logger.info(f"[NLP] Starting explanation generation for transaction: {tx.get('transaction_id')}")
    logger.info(f"[NLP] gemini_service.is_configured = {gemini_service.is_configured}")
    
    try:
        # Try Gemini first if available
        if gemini_service.is_configured:
            try:
                if hasattr(gemini_service, 'generate_shap_explanation'):
                    try:
                        logger.info("[NLP] Using Gemini for NLP explanation")
                        return gemini_service.generate_shap_explanation(tx, explanation_data)
                    except Exception as e:
                        logger.warning("[NLP] Gemini explanation failed, falling back to template: %s", e)
            except Exception as e:
                logger.warning(f"[NLP] Gemini explanation failed: {e}")
                logger.info("[NLP] Falling back to template-based explanation")
        else:
            logger.info("[NLP] Gemini not configured, using template-based explanation")
        
        # Fallback to template-based explanation
        logger.info("[NLP] Using fallback template NLP explanation")
        return _generate_fallback_explanation(tx, explanation_data)
        
    except Exception as e:
        logger.error(f"Error in generate_nlp_explanation_from_importances: {e}")
        return _get_generic_fallback_message()


def _generate_fallback_explanation(tx: Dict[str, Any], explanation_data: Dict[str, Any]) -> str:
    """Generate a template-based explanation when Gemini is not available."""
    try:
        # Extract transaction details
        amount = tx.get("amount", 0)
        category = tx.get("category", "unknown")
        
        # Extract prediction metadata
        probability = float(explanation_data.get("probability", 0))
        threshold = float(explanation_data.get("threshold", 0.5))
        is_anomaly = bool(explanation_data.get("is_anomaly", False))
        action_type = explanation_data.get("action_type", "NORMAL")
        
        # Get top feature if available
        top_features = explanation_data.get("top_features", [])
        if top_features and isinstance(top_features, list) and len(top_features) > 0:
            main_feature = top_features[0].get("feature", "transaction pattern")
            feature_impact = abs(float(top_features[0].get("importance", 0)))
            # Make the feature name more readable
            if "_" in main_feature:
                main_feature = main_feature.replace("_", " ").replace("cat  ", "").replace("num  ", "")
        else:
            main_feature = "transaction pattern"
            feature_impact = 0
        
        # Format the amount with 2 decimal places for consistency
        amount_str = f"₹{float(amount):,.2f}"
        
        if is_anomaly:
            # Anomaly explanation
            base = f"This {amount_str} {category} transaction was flagged as unusual."
            reason = (
                f"The anomaly score ({probability:.2f}) is higher than the alert threshold ({threshold:.2f})."
            )
            if main_feature and feature_impact > 0:
                feature_text = (
                    f"The most significant factor was '{main_feature}' "
                    f"with an impact of {feature_impact:.2f}."
                )
            else:
                feature_text = "The system detected patterns that differ from your typical spending behavior."
            
            return f"{base} {reason} {feature_text}"
        else:
            # Normal transaction explanation
            base = f"This {amount_str} {category} transaction looks normal for your spending patterns."
            reason = (
                f"The anomaly score ({probability:.2f}) is below the alert threshold ({threshold:.2f})."
            )
            if main_feature and feature_impact > 0:
                feature_text = (
                    f"The most significant factor was '{main_feature}', "
                    f"which aligns with your usual spending behavior."
                )
            else:
                feature_text = "This transaction is consistent with your typical spending patterns."
            
            return f"{base} {reason} {feature_text}"
        
    except Exception as e:
        logger.error(f"Error in fallback explanation: {e}")
        return _get_generic_fallback_message()


def _get_generic_fallback_message() -> str:
    """Return a generic fallback message when all else fails."""
    return (
        "This transaction was flagged as potentially unusual based on the model's analysis. "
        "The system identified certain transaction characteristics that deviate from typical patterns."
    )
