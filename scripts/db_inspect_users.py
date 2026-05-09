#!/usr/bin/env python3
"""
Developer utility: Inspect users and data isolation across linked tables.

- Users: list basic info
- For each user: counts of linked records in transactions, anomalies, explanations, feedback, user_feedback
- Data isolation checks:
  * Foreign keys user_id in other tables should correspond to an existing users.id
  * Report any FK rows with missing user
  * Report duplicate usernames and emails
"""

from collections import defaultdict
from contextlib import contextmanager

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


def summarize_users(db):
    users = db.query(models.User).order_by(models.User.created_at.desc()).all()
    print(f"\n=== USERS (total={len(users)}) ===")
    for u in users:
        print({
            "id": u.id,
            "username": u.username,
            "email": u.email,
            "created_at": u.created_at,
            "is_active": u.is_active,
        })
    return users


def count_linked(db, user_id: int):
    counts = {}
    counts["transactions"] = db.query(models.Transaction).filter(models.Transaction.user_id == user_id).count()
    counts["anomalies"] = db.query(models.Anomaly).filter(models.Anomaly.user_id == user_id).count()
    counts["explanations"] = db.query(models.Explanation).filter(models.Explanation.user_id == user_id).count()
    counts["feedback"] = db.query(models.Feedback).filter(models.Feedback.user_id == user_id).count()
    counts["user_feedback"] = db.query(models.UserFeedback).filter(models.UserFeedback.user_id == user_id).count()
    return counts


def data_isolation_checks(db):
    print("\n=== DATA ISOLATION CHECKS ===")
    # Build user id set
    user_ids = {u.id for u in db.query(models.User.id).all()}

    def orphan_rows(model, label):
        rows = db.query(model).all()
        orphans = [r for r in rows if getattr(r, "user_id", None) not in user_ids]
        print(f"{label}: total={len(rows)} orphans={len(orphans)}")
        for r in orphans[:5]:
            print(f"  ORPHAN -> id={getattr(r, 'id', None)} user_id={getattr(r, 'user_id', None)}")

    orphan_rows(models.Transaction, "transactions")
    orphan_rows(models.Anomaly, "anomalies")
    orphan_rows(models.Explanation, "explanations")
    orphan_rows(models.Feedback, "feedback")
    orphan_rows(models.UserFeedback, "user_feedback")

    # Duplicate usernames/emails
    print("\n-- Duplicate checks --")
    d_user = defaultdict(list)
    d_mail = defaultdict(list)
    for u in db.query(models.User).all():
        d_user[u.username].append(u.id)
        d_mail[u.email].append(u.id)
    dup_usernames = {k: v for k, v in d_user.items() if len(v) > 1}
    dup_emails = {k: v for k, v in d_mail.items() if len(v) > 1}

    print(f"duplicate_usernames_count={len(dup_usernames)}")
    if dup_usernames:
        for k, v in list(dup_usernames.items())[:5]:
            print({"username": k, "user_ids": v})

    print(f"duplicate_emails_count={len(dup_emails)}")
    if dup_emails:
        for k, v in list(dup_emails.items())[:5]:
            print({"email": k, "user_ids": v})


def per_user_summaries(db, users):
    print("\n=== PER-USER LINKED COUNTS ===")
    for u in users:
        counts = count_linked(db, u.id)
        print({"user_id": u.id, **counts})


def main():
    print("Inspecting users and data isolation...")
    with get_session() as db:
        users = summarize_users(db)
        per_user_summaries(db, users)
        data_isolation_checks(db)
    print("\nDone.")


if __name__ == "__main__":
    main()
