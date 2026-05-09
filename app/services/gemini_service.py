import os
import json
import logging
import sys
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Configure logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

logger.info("=== gemini_service module loading ===")

# Load environment variables from .env file
try:
    logger.info("Loading environment variables...")
    load_dotenv()
    logger.info(f"Environment variables loaded. GOOGLE_API_KEY present: {'GOOGLE_API_KEY' in os.environ}")
except Exception as e:
    logger.error(f"Failed to load .env file: {e}", exc_info=True)
    raise

try:
    logger.info("Importing google.generativeai...")
    import google.generativeai as genai
    logger.info("Successfully imported google.generativeai")
except ImportError as e:
    logger.error("Failed to import google.generativeai. Make sure it's installed in your environment.")
    raise

logger.info("=== gemini_service module loaded successfully ===")

class GeminiService:
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.model_name = os.getenv("GOOGLE_AI_MODEL", "gemini-1.5-pro")
        
        logger.info(f"[GeminiService] Checking configuration...")
        logger.info(f"[GeminiService] GOOGLE_API_KEY present: {bool(self.api_key)}")
        
        self.is_configured = bool(self.api_key)
        logger.info(f"[GeminiService] Initial is_configured: {self.is_configured}")
        
        if self.is_configured:
            try:
                logger.info("[GeminiService] Attempting to initialize Gemini...")
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(self.model_name)
                logger.info(f"[GeminiService] Successfully initialized Gemini with model: {self.model_name}")
            except Exception as e:
                logger.error(f"[GeminiService] Failed to initialize Gemini: {e}", exc_info=True)
                self.is_configured = False
        else:
            logger.warning("[GeminiService] Gemini not configured - GOOGLE_API_KEY not found in environment")
        
    def generate_shap_explanation(self, transaction: Dict[str, Any], shap_data: Dict[str, Any]) -> str:
        """Generate a natural language explanation using Gemini."""
        if not self.is_configured:
            raise ValueError("Gemini is not properly configured")

        try:
            # Prepare the prompt
            prompt = self._build_shap_prompt(transaction, shap_data)
            
            # Generate the explanation
            response = self.model.generate_content(prompt)
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Error generating Gemini explanation: {e}")
            raise
    
    def _build_shap_prompt(self, transaction: Dict[str, Any], shap_data: Dict[str, Any]) -> str:
        """Build a detailed prompt for Gemini based on transaction and SHAP data."""
        amount = transaction.get("amount", 0)
        category = transaction.get("category", "unknown")
        probability = transaction.get("probability", 0)
        threshold = shap_data.get("threshold", 0.5)
        
        top_features = shap_data.get("top_features", [])
        
        prompt = f"""
        You are a helpful financial assistant that explains transaction anomalies in simple terms.
        
        Transaction details:
        - Amount: ₹{amount:,.2f}
        - Category: {category}
        - Anomaly score: {probability:.2f} (threshold: {threshold:.2f})
        
        The model identified these key factors in its decision:
        """
        
        for i, feature in enumerate(top_features[:5], 1):
            prompt += f"{i}. {feature.get('name', 'Unknown')}: {feature.get('shap_value', 0):.4f}\n"
        
        prompt += """
        Please provide a clear, concise explanation (2-3 sentences) that:
        1. States why the transaction was flagged
        2. References the most important factors
        3. Is easy for a non-technical user to understand
        
        Keep the tone professional but friendly, and avoid financial jargon.
        """
        
        return prompt

# Singleton instance
gemini_service = GeminiService()
