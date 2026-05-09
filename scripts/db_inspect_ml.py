#!/usr/bin/env python3
"""
Developer utility: Inspect ML-related database contents for AI Personal Finance Analyzer.

Notes:
- transactions: feature source (user spending records)
- anomalies: labels (positive samples flagged by the model/background scorer)
- feedback / user_feedback: user-provided evaluation signals
- explanations: model interpretability data for flagged items
- There is NO permanent "training dataset" table; training data is generated on-demand from
  these tables (see app/ml_retrain_service.py -> prepare_training_data()) and exported to CSV.
"""

from contextlib import contextmanager
from typing import Any

try:
    from app.db import SessionLocal
    from app import models
except Exception as e:
    print("Failed to import app modules. Ensure you run this from project root.")
    print(f"Import error: {e}")
    raise


@contextmanager
def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        try:
            db.close()
        except Exception:
            pass


def safe_get(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def print_count_and_samples(db, label: str, model, fields: list[str]):
    print(f"\n--- {label.upper()} ---")
    try:
        count = db.query(model).count()
    except Exception as e:
        print(f"(skipped) Could not query '{label}': {e}")
        return

    print(f"count = {count}")
    if count == 0:
        return

    try:
        rows = db.query(model).order_by(model.id.desc()).limit(5).all()
    except Exception as e:
        print(f"(skipped) Failed to fetch sample rows for '{label}': {e}")
        return

    for r in rows:
        preview = {name: safe_get(r, name) for name in fields}
        print(preview)


def main():
    print("Inspecting ML-related tables...")
    with get_session() as db:
        # Transactions (feature source)
        print_count_and_samples(
            db,
            "transactions",
            models.Transaction,
            ["id", "user_id", "amount", "category", "timestamp"],
        )

        # Anomalies (labels)
        print_count_and_samples(
            db,
            "anomalies",
            models.Anomaly,
            ["id", "transaction_id", "user_id", "anomaly_score", "description", "created_at"],
        )

        # Explanations (interpretability)
        print_count_and_samples(
            db,
            "explanations",
            models.Explanation,
            ["id", "transaction_id", "user_id", "model_type", "created_at"],
        )

        # Feedback (binary correctness)
        print_count_and_samples(
            db,
            "feedback",
            models.Feedback,
            ["id", "transaction_id", "user_id", "is_anomaly_correct", "feedback_text", "created_at"],
        )

        # UserFeedback (typed qualitative feedback)
        print_count_and_samples(
            db,
            "user_feedback",
            models.UserFeedback,
            ["id", "transaction_id", "user_id", "feedback_type", "comments", "created_at"],
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
