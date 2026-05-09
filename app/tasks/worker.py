# app/tasks/worker.py
import os
import asyncio
import logging
import logging.handlers
import traceback
import sys
from datetime import datetime

# Configure logging to both console and file
log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
log_file = 'worker.log'

# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)
log_path = os.path.join('logs', log_file)

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    handlers=[
        logging.handlers.RotatingFileHandler(
            log_path, maxBytes=10485760, backupCount=5  # 10MB per file, keep 5 files
        ),
        logging.StreamHandler(sys.stdout)
    ]
)

from redis import Redis, exceptions as redis_exceptions
from rq import Queue, get_current_job, Worker

# Use the async background job you moved to background_job.py
from app.tasks.background_job import background_score_and_persist as background_job_async

# Module-level logger with enhanced configuration
logger = logging.getLogger("worker")
logger.setLevel(logging.INFO)

# Add file handler if not already added
if not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in logger.handlers):
    file_handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10485760, backupCount=5
    )
    file_handler.setFormatter(logging.Formatter(log_format))
    logger.addHandler(file_handler)

logger.info("=" * 80)
logger.info("Starting worker with PID: %s", os.getpid())
logger.info("Environment: DISABLE_ML=%s, APP_DISABLE_MODEL_IN_API=%s", 
           os.getenv("DISABLE_ML"), os.getenv("APP_DISABLE_MODEL_IN_API"))
logger.info("=" * 80)

DISABLE_ML = os.getenv("DISABLE_ML", "0").lower() in ("1", "true", "yes")

def _persist_demo_result(tx_id: int, user_id: int):
    """
    Persist a safe placeholder result when ML is disabled.
    Replace `persist_score_result` with your project's actual persistence function.
    If you use SQLAlchemy or direct DB, below example shows a fallback update.
    """
    result_payload = {
        "tx_id": tx_id,
        "user_id": user_id,
        "score": None,
        "is_flagged": False,
        "ml_disabled": True,
        "explanation": "ML disabled for local demo (model not loaded to avoid memory issues)",
        "processed_at": datetime.utcnow().isoformat()
    }

    # Try project-specific persistence function if available
    try:
        # If your project provides a helper to save scoring results, call it here.
        # Example name (replace if different): save_score_result_to_db
        from app.tasks.persistence import save_score_result_to_db  # <-- adjust if different
        save_score_result_to_db(result_payload)
        logger.info("[worker][demo] persisted demo result via save_score_result_to_db for tx=%s", tx_id)
        return
    except Exception:
        logger.debug("[worker][demo] save_score_result_to_db not available, falling back to generic DB update")

    # Generic SQLAlchemy fallback (adjust models/session names to your project)
    try:
        from app.db import SessionLocal  # adjust to your project's DB session import
        from app.models import Transaction  # adjust to your project's transaction model
        db = SessionLocal()
        txn = db.query(Transaction).filter(Transaction.id == tx_id).one_or_none()
        if txn:
            # Adapt attribute names to your schema
            txn.ml_disabled = True
            txn.score = None
            txn.is_flagged = False
            txn.explanation = result_payload["explanation"]
            txn.processed_at = datetime.utcnow()
            db.add(txn)
            db.commit()
            db.close()
            logger.info("[worker][demo] persisted demo result via SQLAlchemy for tx=%s", tx_id)
            return
        else:
            logger.warning("[worker][demo] transaction not found for tx=%s", tx_id)
    except Exception as e:
        logger.exception("[worker][demo] Generic DB persistence failed for tx=%s: %s", tx_id, e)

    # Final fallback: write a JSON file record (safe, non-blocking)
    try:
        import json
        out_dir = os.path.join("logs", "demo_results")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"tx_{tx_id}.json"), "w") as fh:
            json.dump(result_payload, fh, indent=2)
        logger.info("[worker][demo] persisted demo result to file for tx=%s", tx_id)
    except Exception as e:
        logger.exception("[worker][demo] failed to persist demo result for tx=%s: %s", tx_id, e)


def _run_coro(coro):
    """Run an async coroutine from a sync RQ worker process safely."""
    try:
        # Works when no loop is running
        asyncio.run(coro)
    except RuntimeError:
        # If a loop exists or run() failed, spin up a fresh loop
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(coro)
        finally:
            try:
                loop.close()
            except Exception:
                pass


def rq_background_score_and_persist(transaction_id: int, user_id: int) -> None:
    """Sync wrapper that RQ executes; it runs the async job."""
    job = get_current_job()
    jid = job.id if job else "no-job-id"
    logger.info(f"[worker] scoring tx={transaction_id} user={user_id} ({jid})")
    
    # -------------- NEW: demo/disable check --------------
    if DISABLE_ML:
        logger.info("[worker] DISABLE_ML detected -> persisting demo placeholder for tx=%s", transaction_id)
        _persist_demo_result(transaction_id, user_id)
        logger.info("[worker] demo placeholder persisted for tx=%s; job finished", transaction_id)
        return {"status": "demo_persisted", "tx_id": transaction_id}
    # ----------------------------------------------------
    
    try:
        _run_coro(background_job_async(transaction_id, user_id))
        logger.info(f"[worker] done tx={transaction_id}")
    except Exception as e:
        logger.error(f"[worker] FAILED tx={transaction_id}: {e}\n{traceback.format_exc()}")
        raise


# Legacy alias for old enqueued jobs (kept intentionally)
_score_and_persist_job = rq_background_score_and_persist


def get_redis_connection() -> Redis:
    """Create a Redis connection using REDIS_URL or fall back to localhost."""
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    try:
        return Redis.from_url(redis_url)
    except Exception:
        return Redis()  # very last fallback


def enqueue_background_score(transaction_id: int, user_id: int):
    """Called by the API to enqueue background scoring."""
    conn = get_redis_connection()
    q = Queue("scoring", connection=conn)

    # Deterministic job id for idempotency
    job_id = f"score-{int(user_id)}-{int(transaction_id)}"

    job = q.enqueue(
        rq_background_score_and_persist,  # pass the callable, not a string
        transaction_id,
        user_id,
        job_id=job_id,
        retry=None,
    )
    logger.info(
        f"[rq] enqueued job id={job.id} queue=scoring tx={transaction_id} user={user_id}"
    )
    return {"job_id": job.id, "status": "queued"}


def run_worker(queue_name: str = "scoring") -> None:
    """Start an RQ worker bound to the configured Redis and queue."""
    conn = get_redis_connection()
    q = Queue(name=queue_name, connection=conn)
    worker = Worker([q], connection=conn)
    logger.info(f"[rq] worker starting for queue={queue_name}")
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    # CLI bootstrap: python -m app.tasks.worker
    run_worker()