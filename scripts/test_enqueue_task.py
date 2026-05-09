#!/usr/bin/env python3
# Requirements: requests, redis, rq
"""
Race-resistant integration test for enqueueing background scoring via Redis + RQ.

- Adds project root to sys.path so PYTHONPATH is not required.
- Registers (or reuses) a test user and logs in to get a JWT token.
- Posts a transaction to /transactions and measures response time.
- Polls RQ registries (queued/started/finished/failed) for up to 20s to detect the job, even if worker consumes it instantly.

Exit codes:
- 0: Success (job observed in any registry)
- 1: Infra or HTTP failure (e.g., cannot connect, login failure)
- 2: Job failed (observed in FailedJobRegistry with diagnostics) or not found after timeout
"""

import os
import sys
import time
import json
import traceback
from datetime import datetime
from pathlib import Path

# Ensure project root on sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import requests
from redis import Redis
from rq import Queue
from rq.registry import StartedJobRegistry, FinishedJobRegistry, FailedJobRegistry

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("QUEUE_NAME", "scoring")

USERNAME_PREFIX = "itest_"
PASSWORD = "itest_password_123!"


def register_user(username: str, email: str, password: str) -> bool:
    url = f"{BASE_URL}/auth/register"
    try:
        r = requests.post(url, json={
            "username": username,
            "email": email,
            "password": password
        }, timeout=5)
        if r.status_code == 201:
            print(f"[register] Created test user {username}")
            return True
        # Tolerate duplicate user/email cases
        if r.status_code in (400, 409):
            txt = (r.text or "").lower()
            if "exist" in txt or "already" in txt or "duplicate" in txt:
                print(f"[register] User {username} already exists; reusing")
                return True
        print(f"[register] Unexpected response {r.status_code}: {r.text}")
        return False
    except Exception:
        print("[register] Exception during registration:")
        traceback.print_exc()
        return False


def login_user(username: str, password: str) -> str | None:
    url = f"{BASE_URL}/auth/login"
    try:
        r = requests.post(url, json={
            "username": username,
            "password": password
        }, timeout=5)
        if r.status_code == 200:
            data = r.json()
            token = data.get("access_token")
            if token:
                print(f"[login] Logged in as {username}")
                return token
            print("[login] No access_token in response")
            return None
        print(f"[login] Unexpected response {r.status_code}: {r.text}")
        return None
    except Exception:
        print("[login] Exception during login:")
        traceback.print_exc()
        return None


def post_transaction(token: str) -> tuple[int | None, float]:
    url = f"{BASE_URL}/transactions"
    headers = {"Authorization": f"Bearer {token}"}
    # Fetch user id for required field in request body
    user_id = None
    try:
        r_me = requests.get(f"{BASE_URL}/auth/me/mini", headers=headers, timeout=5)
        if r_me.status_code == 200:
            user_id = int(r_me.json().get("id") or 0)
    except Exception:
        user_id = None
    if not user_id:
        # Fallback to 1 if endpoint unavailable; API may still accept
        user_id = 1
    payload = {"user_id": user_id, "amount": 12.34, "category": "Groceries"}
    start = time.perf_counter()
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=5)
    except Exception:
        print("[transactions] Exception during POST /transactions:")
        traceback.print_exc()
        return None, 9999.0
    duration = time.perf_counter() - start
    if r.status_code == 201:
        try:
            data = r.json()
        except Exception:
            data = {}
        tx_id = data.get("id")
        print(f"[transactions] Created tx_id={tx_id} in {duration*1000:.1f} ms")
        if duration >= 1.0:
            print("⚠️  POST /transactions took >= 1s; background offloading may not be effective")
        return tx_id, duration
    else:
        print(f"[transactions] Unexpected response {r.status_code}: {r.text}")
        return None, duration


def snapshot_ids(conn: Redis) -> set[str]:
    q = Queue(name=QUEUE_NAME, connection=conn)
    ids = set()
    try:
        ids.update(q.job_ids)
    except Exception:
        pass
    try:
        ids.update(StartedJobRegistry(queue=q).get_job_ids())
    except Exception:
        pass
    try:
        ids.update(FinishedJobRegistry(queue=q).get_job_ids())
    except Exception:
        pass
    try:
        ids.update(FailedJobRegistry(queue=q).get_job_ids())
    except Exception:
        pass
    return ids


def poll_for_job(conn: Redis, before_ids: set[str], timeout_s: float = 20.0, interval_s: float = 0.5) -> tuple[str | None, str | None]:
    q = Queue(name=QUEUE_NAME, connection=conn)
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        try:
            current_ids = set(q.job_ids)
        except Exception:
            current_ids = set()
        new_in_queue = list(current_ids - before_ids)
        if new_in_queue:
            return new_in_queue[0], "queued"

        try:
            started = set(StartedJobRegistry(queue=q).get_job_ids())
            new_started = list(started - before_ids)
            if new_started:
                return new_started[0], "started"
        except Exception:
            pass

        try:
            finished = set(FinishedJobRegistry(queue=q).get_job_ids())
            new_finished = list(finished - before_ids)
            if new_finished:
                return new_finished[0], "finished"
        except Exception:
            pass

        try:
            failed = set(FailedJobRegistry(queue=q).get_job_ids())
            new_failed = list(failed - before_ids)
            if new_failed:
                return new_failed[0], "failed"
        except Exception:
            pass

        time.sleep(interval_s)
    return None, None


def main() -> int:
    # Prepare test identity
    ts_suffix = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    username = f"{USERNAME_PREFIX}{ts_suffix}"
    email = f"{username}@example.com"

    # Connect to Redis and snapshot current job IDs across registries
    try:
        conn = Redis.from_url(REDIS_URL)
        q = Queue(name=QUEUE_NAME, connection=conn)
        before_ids = snapshot_ids(conn)
        print(f"[queue] Starting count={q.count}")
    except Exception:
        print("❌ Could not connect to Redis. Set REDIS_URL or start Redis.")
        traceback.print_exc()
        return 1

    # Register or reuse user
    if not register_user(username, email, PASSWORD):
        print("❌ Registration failed and user does not exist")
        return 1

    # Login
    token = login_user(username, PASSWORD)
    if not token:
        print("❌ Login failed; cannot continue")
        return 1

    # Post a transaction and time the response
    tx_id, duration = post_transaction(token)
    if tx_id is None:
        print("❌ Transaction creation failed")
        return 1

    # Poll registries up to 20 seconds
    job_id, where = poll_for_job(conn, before_ids, timeout_s=20.0, interval_s=0.5)
    if job_id and where:
        if where == "failed":
            # Print diagnostics for failed job
            try:
                job = q.fetch_job(job_id)
                exc = getattr(job, "exc_info", None)
                print(f"❌ Job failed: id={job_id}; exception=\n{exc or 'N/A'}")
            except Exception:
                print(f"❌ Job failed: id={job_id}; exception info unavailable")
            return 2
        print(f"✅ Observed job {job_id} in registry: {where}")
        return 0

    # No job found within timeout — print diagnostics and exit 1
    try:
        after_ids = snapshot_ids(conn)
        count = q.count
    except Exception:
        after_ids = set()
        count = -1
    diff = list(after_ids - before_ids)
    print(f"❌ No job observed within timeout. queue.count={count}, new_ids={diff}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
