import logging

logger = logging.getLogger(__name__)
logger.info("Importing services package...")

try:
    logger.info("Attempting to import gemini_service...")
    from .gemini_service import gemini_service
    logger.info("Successfully imported gemini_service")
    
    # This ensures the gemini_service singleton is created when the services package is imported
    __all__ = ['gemini_service']
    
except Exception as e:
    logger.error(f"Failed to import gemini_service: {e}", exc_info=True)
    raise
