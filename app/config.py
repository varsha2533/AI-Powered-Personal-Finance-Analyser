"""Application configuration settings."""
import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    class Config:
        extra = 'ignore'  # Ignore extra environment variables
        env_file = '.env.worker'
        env_file_encoding = 'utf-8'
        case_sensitive = True
        
    # ML Settings
    DISABLE_ML: bool = False
    APP_DISABLE_MODEL_IN_API: bool = False
    
    # Redis
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    
    # Explanation Limits
    MAX_EXPLANATION_MEMORY_MB: float = 400.0
    EXPLANATION_TIMEOUT_S: int = 20
    
    # Threading
    OMP_NUM_THREADS: int = 1
    MKL_NUM_THREADS: int = 1
    OPENBLAS_NUM_THREADS: int = 1
    NUMEXPR_NUM_THREADS: int = 1

# Create settings instance
settings = Settings()

# Apply thread settings
os.environ.update({
    "OMP_NUM_THREADS": str(settings.OMP_NUM_THREADS),
    "MKL_NUM_THREADS": str(settings.MKL_NUM_THREADS),
    "OPENBLAS_NUM_THREADS": str(settings.OPENBLAS_NUM_THREADS),
    "NUMEXPR_NUM_THREADS": str(settings.NUMEXPR_NUM_THREADS),
})
