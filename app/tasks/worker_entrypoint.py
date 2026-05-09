#!/usr/bin/env python3
# Load environment variables before any other imports
import os
from dotenv import load_dotenv
load_dotenv()

import multiprocessing
# Set spawn method to avoid macOS fork/ObjC crashes
multiprocessing.set_start_method('spawn', force=True)

import sys
import logging
from pathlib import Path
from redis import Redis
from rq import Worker, Queue, Connection

# ============ PROCESS CONFIGURATION ============
# Set process role for ML loading logic
os.environ["APP_PROCESS_ROLE"] = "worker"

# ML Configuration - Force enable ML for the worker
os.environ["DISABLE_ML"] = "0"

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("worker")

# Import services to ensure they're initialized
logger.info("Initializing services...")
try:
    from app import services  # This will trigger GeminiService initialization
    logger.info("Services initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize services: {e}", exc_info=True)

# Verify ML configuration
DISABLE_ML = os.getenv("DISABLE_ML", "0").lower() in ("1", "true", "yes")

if DISABLE_ML:
    logger.error("ML is disabled but should be enabled for the worker. Check environment variables.")
    sys.exit(1)

# Import MODEL_PATH from background_job to ensure consistency
from app.tasks.background_job import MODEL_PATH
logger.info("[ML_CONFIG] Worker will load model from: %s", MODEL_PATH)
logger.info("[ML_CONFIG] Model exists: %s", MODEL_PATH.exists())
# ===============================================

def main():
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    logger.info("Using REDIS_URL=%s", redis_url)
    try:
        conn = Redis.from_url(redis_url)
        conn.ping()
        logger.info("Redis ping successful")
    except Exception as e:
        logger.critical("Redis ping failed: %s", e, exc_info=True)
        sys.exit(1)

    queue = Queue("scoring", connection=conn)
    with Connection(conn):
        worker = Worker([queue], connection=conn, name=f"worker.{os.getpid()}")
        logger.info("Starting worker.")
        worker.work(with_scheduler=True)

if __name__ == "__main__":
    main()
