#!/usr/bin/env python3
"""
Temporary smoke test to call enqueue_background_score outside the API layer.
It enqueues a scoring job for transaction_id=999999 and user_id=1 and prints the job_id.
Run from project root: python scripts/smoke_enqueue_test.py
"""

from app.tasks.worker import enqueue_background_score


def main() -> int:
    job_id = enqueue_background_score(999999, 1)
    print(f"enqueue_background_score returned job_id: {job_id}")
    return 0 if job_id else 1


if __name__ == "__main__":
    raise SystemExit(main())
