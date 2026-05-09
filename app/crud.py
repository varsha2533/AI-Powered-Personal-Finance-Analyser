from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from typing import List, Optional, Type, TypeVar, Any
from datetime import datetime, timedelta
from calendar import monthrange

from app import models, schemas

T = TypeVar("T")

# Password hashing utility using bcrypt_sha256 (with bcrypt fallback for old hashes)
from passlib.context import CryptContext
from passlib.hash import bcrypt_sha256

pwd_context = CryptContext(schemes=["bcrypt_sha256"], deprecated="auto")

# Verify configured schemes in logs
try:
    print("Active hashing schemes:", pwd_context.schemes())
except Exception:
    pass


def hash_password(password: str) -> str:
    """Hash a password using bcrypt_sha256 explicitly."""
    hashed = bcrypt_sha256.hash(password)
    try:
        print("[crud] Password hashed with scheme: bcrypt_sha256")
    except Exception:
        pass
    return hashed


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against its hash (supports bcrypt_sha256 and bcrypt)."""
    return pwd_context.verify(password, hashed)


# ============================
# USER CRUD
# ============================


def create_user(db: Session, user: schemas.UserCreate) -> Optional[models.User]:
    """Create a new user with hashed password."""
    try:
        existing_user = (
            db.query(models.User)
            .filter(
                (models.User.username == user.username)
                | (models.User.email == user.email)
            )
            .first()
        )
        if existing_user:
            return None

        hashed_password = hash_password(user.password)
        db_user = models.User(
            username=user.username,
            email=user.email,
            hashed_password=hashed_password,
        )
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        return db_user
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating user: {e}")
        return None


def get_user_by_id(db: Session, user_id: int) -> Optional[models.User]:
    """Get a user by their ID."""
    return db.query(models.User).filter(models.User.id == user_id).first()


def get_user_by_username(db: Session, username: str) -> Optional[models.User]:
    """Get a user by their username."""
    return db.query(models.User).filter(models.User.username == username).first()


def get_user_by_email(db: Session, email: str) -> Optional[models.User]:
    """Get a user by their email."""
    return db.query(models.User).filter(models.User.email == email).first()


def authenticate_user(
    db: Session, username: str, password: str
) -> Optional[models.User]:
    """Authenticate a user with username and password."""
    user = get_user_by_username(db, username)
    if user and verify_password(password, user.hashed_password):
        return user
    return None


def update_user(
    db: Session, user_id: int, user_update: schemas.UserUpdate
) -> Optional[models.User]:
    """Update user information."""
    try:
        db_user = get_user_by_id(db, user_id)
        if not db_user:
            return None

        if user_update.username is not None:
            existing_user = (
                db.query(models.User)
                .filter(
                    models.User.username == user_update.username,
                    models.User.id != user_id,
                )
                .first()
            )
            if existing_user:
                return None
            db_user.username = user_update.username

        if user_update.email is not None:
            existing_user = (
                db.query(models.User)
                .filter(
                    models.User.email == user_update.email,
                    models.User.id != user_id,
                )
                .first()
            )
            if existing_user:
                return None
            db_user.email = user_update.email

        if user_update.password is not None:
            db_user.hashed_password = hash_password(user_update.password)

        if user_update.is_active is not None:
            db_user.is_active = user_update.is_active

        db.commit()
        db.refresh(db_user)
        return db_user
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error updating user: {e}")
        return None


def delete_user(db: Session, user_id: int) -> bool:
    """Delete a user and all associated data."""
    try:
        db_user = get_user_by_id(db, user_id)
        if not db_user:
            return False

        db.delete(db_user)
        db.commit()
        return True
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error deleting user: {e}")
        return False


def list_users(
    db: Session, skip: int = 0, limit: int = 100, active_only: bool = True
) -> List[models.User]:
    """List users, optionally filtered by active status."""
    query = db.query(models.User)
    if active_only:
        query = query.filter(models.User.is_active == True)  # noqa: E712
    return query.order_by(models.User.created_at.desc()).offset(skip).limit(limit).all()


def create_object(db: Session, model: Type[T], obj_in: Any) -> Optional[T]:
    """Generic helper to create a DB object from a Pydantic schema."""
    try:
        db_obj = model(**obj_in.dict())
        db.add(db_obj)
        db.commit()
        db.refresh(db_obj)
        return db_obj
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating {model.__name__}: {e}")
        return None


# ============================
# TRANSACTIONS
# ============================


def create_transaction(
    db: Session, transaction: schemas.TransactionCreate, user_id: int
) -> Optional[models.Transaction]:
    """Create a new transaction."""
    try:
        has_ts = getattr(transaction, "timestamp", None) is not None
        kwargs = {
            "user_id": user_id,
            "amount": transaction.amount,
            "category": transaction.category,
            "data_scope": "user",
            "timestamp_provided": bool(has_ts),
        }
        kwargs["timestamp"] = transaction.timestamp if has_ts else datetime.utcnow()
        db_obj = models.Transaction(**kwargs)
        db.add(db_obj)
        db.commit()
        db.refresh(db_obj)
        return db_obj
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating Transaction: {e}")
        return None


def get_transaction_by_id(
    db: Session, transaction_id: int
) -> Optional[models.Transaction]:
    """Get a transaction by its ID."""
    return (
        db.query(models.Transaction)
        .filter(models.Transaction.id == transaction_id)
        .first()
    )


def get_transaction_by_id_for_user(
    db: Session, transaction_id: int, user_id: int
) -> Optional[models.Transaction]:
    """Get a transaction by its ID only if it belongs to the given user."""
    return (
        db.query(models.Transaction)
        .filter(models.Transaction.user_id == user_id)
        .filter(models.Transaction.data_scope == "user")
        .filter(models.Transaction.id == transaction_id)
        .first()
    )


def list_transactions(
    db: Session, skip: int = 0, limit: int = 200, user_id: Optional[int] = None
) -> List[models.Transaction]:
    """List transactions, optionally filtered by user_id."""
    query = db.query(models.Transaction)
    if user_id is not None:
        query = (
            query.filter(models.Transaction.user_id == user_id)
            .filter(models.Transaction.data_scope == "user")
        )
    return (
        query.order_by(models.Transaction.timestamp.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


def delete_transaction_and_related(
    db: Session, transaction_id: int, user_id: int
) -> bool:
    """
    Delete a transaction (only if it belongs to the user)
    and all related records: explanations, anomalies, feedback, user_feedback.
    """
    try:
        tx = get_transaction_by_id_for_user(db, transaction_id, user_id)
        if not tx:
            return False

        db.query(models.Explanation).filter(
            models.Explanation.transaction_id == transaction_id
        ).delete(synchronize_session=False)

        db.query(models.Anomaly).filter(
            models.Anomaly.transaction_id == transaction_id
        ).delete(synchronize_session=False)

        db.query(models.Feedback).filter(
            models.Feedback.transaction_id == transaction_id
        ).delete(synchronize_session=False)

        db.query(models.UserFeedback).filter(
            models.UserFeedback.transaction_id == transaction_id
        ).delete(synchronize_session=False)

        db.delete(tx)
        db.commit()
        return True
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error deleting transaction and related data: {e}")
        return False


# ============================
# EXPLANATIONS (UPDATED)
# ============================


def get_latest_explanation_for_transaction(
    db: Session, transaction_id: int, user_id: int
) -> Optional[models.Explanation]:
    """Fetch the most recent saved explanation for a transaction."""
    return (
        db.query(models.Explanation)
        .join(
            models.Transaction,
            models.Transaction.id == models.Explanation.transaction_id,
        )
        .filter(
            models.Explanation.transaction_id == transaction_id,
            models.Transaction.user_id == user_id,
        )
        .order_by(models.Explanation.created_at.desc())
        .first()
    )


def create_or_update_explanation_once(
    db: Session, explanation: schemas.ExplanationCreate, user_id: int
) -> Optional[models.Explanation]:
    """
    Save ONE explanation per transaction.
    - If explanation already exists → update NLP text only.
    - If none exists → create a new explanation.
    """
    existing = get_latest_explanation_for_transaction(
        db, explanation.transaction_id, user_id
    )

    if existing:
        existing.natural_language_explanation = (
            explanation.natural_language_explanation
        )
        db.commit()
        db.refresh(existing)
        return existing

    try:
        db_expl = models.Explanation(
            transaction_id=explanation.transaction_id,
            user_id=user_id,
            model_type=explanation.model_type,
            explanation_data=explanation.explanation_data,
            natural_language_explanation=explanation.natural_language_explanation,
            source=getattr(explanation, "source", "XGB_V7"),
        )
        db.add(db_expl)
        db.commit()
        db.refresh(db_expl)
        return db_expl
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating explanation: {e}")
        return None


def get_explanations_by_transaction_id(
    db: Session, transaction_id: int
) -> List[models.Explanation]:
    """Still supports fetching all explanations if needed."""
    return (
        db.query(models.Explanation)
        .filter(models.Explanation.transaction_id == transaction_id)
        .all()
    )


def get_latest_explanation_for_tx_model_user(
    db: Session,
    transaction_id: int,
    user_id: int,
    model_type: Optional[str] = None,
) -> Optional[models.Explanation]:
    """Backwards-compatible helper used by /transactions/{id}/explanation."""
    return get_latest_explanation_for_transaction(
        db=db,
        transaction_id=transaction_id,
        user_id=user_id,
    )


# ============================
# ANOMALIES
# ============================


def create_anomaly(
    db: Session, anomaly: schemas.AnomalyCreate, user_id: int
) -> Optional[models.Anomaly]:
    """Create a new anomaly for a user's transaction."""
    try:
        db_anom = models.Anomaly(
            transaction_id=anomaly.transaction_id,
            user_id=user_id,
            anomaly_score=anomaly.anomaly_score,
            description=anomaly.description,
        )
        db.add(db_anom)
        db.commit()
        db.refresh(db_anom)
        return db_anom
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating anomaly: {e}")
        return None


def get_anomaly_by_id(
    db: Session, anomaly_id: int
) -> Optional[models.Anomaly]:
    """Get an anomaly by its ID."""
    return (
        db.query(models.Anomaly)
        .filter(models.Anomaly.id == anomaly_id)
        .first()
    )


def get_anomaly_by_id_for_user(
    db: Session, anomaly_id: int, user_id: int
) -> Optional[models.Anomaly]:
    """Get an anomaly only if its transaction belongs to the given user."""
    return (
        db.query(models.Anomaly)
        .join(models.Transaction, models.Transaction.id == models.Anomaly.transaction_id)
        .filter(models.Transaction.user_id == user_id)
        .filter(models.Transaction.data_scope == "user")
        .filter(models.Anomaly.id == anomaly_id)
        .first()
    )


def get_anomaly_by_transaction_id(
    db: Session,
    transaction_id: int,
    user_id: Optional[int] = None,
) -> Optional[models.Anomaly]:
    """
    Get the anomaly row for a given transaction, optionally filtered by user.
    """
    query = db.query(models.Anomaly).filter(
        models.Anomaly.transaction_id == transaction_id
    )
    if user_id is not None:
        query = query.filter(models.Anomaly.user_id == user_id)
    return query.first()


def list_anomalies(
    db: Session,
    skip: int = 0,
    limit: int = 200,
    transaction_id: Optional[int] = None,
    user_id: Optional[int] = None,
) -> List[models.Anomaly]:
    """List anomalies, optionally filtered by transaction_id and user_id."""
    query = db.query(models.Anomaly)
    if transaction_id is not None:
        query = query.filter(models.Anomaly.transaction_id == transaction_id)
    if user_id is not None:
        query = query.join(models.Transaction).filter(
            models.Transaction.user_id == user_id
        ).filter(models.Transaction.data_scope == "user")
    return query.offset(skip).limit(limit).all()


# ============================
# FEEDBACK
# ============================


def create_feedback(
    db: Session, feedback: schemas.FeedbackCreate, user_id: int
) -> Optional[models.Feedback]:
    """Create a new feedback for a user's transaction."""
    try:
        db_fb = models.Feedback(
            transaction_id=feedback.transaction_id,
            user_id=user_id,
            feedback_text=feedback.feedback_text,
            is_anomaly_correct=feedback.is_anomaly_correct,
        )
        db.add(db_fb)
        db.commit()
        db.refresh(db_fb)
        return db_fb
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating feedback: {e}")
        return None


def get_feedback_by_id(
    db: Session, feedback_id: int
) -> Optional[models.Feedback]:
    """Get feedback by its ID."""
    return (
        db.query(models.Feedback)
        .filter(models.Feedback.id == feedback_id)
        .first()
    )


def get_feedback_by_id_for_user(
    db: Session, feedback_id: int, user_id: int
) -> Optional[models.Feedback]:
    """Get feedback only if its transaction belongs to the given user."""
    return (
        db.query(models.Feedback)
        .join(models.Transaction, models.Transaction.id == models.Feedback.transaction_id)
        .filter(models.Transaction.user_id == user_id)
        .filter(models.Feedback.id == feedback_id)
        .first()
    )


def list_feedbacks(
    db: Session,
    skip: int = 0,
    limit: int = 200,
    transaction_id: Optional[int] = None,
    user_id: Optional[int] = None,
) -> List[models.Feedback]:
    """List feedbacks, optionally filtered by transaction_id and user_id."""
    query = db.query(models.Feedback)
    if transaction_id is not None:
        query = query.filter(models.Feedback.transaction_id == transaction_id)
    if user_id is not None:
        query = query.join(models.Transaction).filter(
            models.Transaction.user_id == user_id
        )
    return query.offset(skip).limit(limit).all()


# ============================
# USER FEEDBACK (MANUAL LABELING)
# ============================


def create_user_feedback(
    db: Session, user_feedback: schemas.UserFeedbackCreate, user_id: int
) -> Optional[models.UserFeedback]:
    """Create a new user feedback row for a transaction (manual labelling)."""
    try:
        transaction = get_transaction_by_id(db, user_feedback.transaction_id)
        if not transaction or transaction.user_id != user_id:
            return None

        db_user_feedback = models.UserFeedback(
            transaction_id=user_feedback.transaction_id,
            user_id=user_id,
            feedback_type=user_feedback.feedback_type,
            comments=user_feedback.comments,
        )
        db.add(db_user_feedback)
        db.commit()
        db.refresh(db_user_feedback)
        return db_user_feedback
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error creating user feedback: {e}")
        return None


def get_user_feedback_by_id(
    db: Session, feedback_id: int, user_id: int
) -> Optional[models.UserFeedback]:
    """Get a user feedback by its ID (only if owned by the user)."""
    user_feedback = (
        db.query(models.UserFeedback)
        .filter(models.UserFeedback.id == feedback_id)
        .first()
    )
    if user_feedback and user_feedback.user_id == user_id:
        return user_feedback
    return None


def get_user_feedback_by_transaction(
    db: Session, transaction_id: int, user_id: int
) -> Optional[models.UserFeedback]:
    """Get user feedback for a specific transaction (only if owned by the user)."""
    transaction = get_transaction_by_id(db, transaction_id)
    if not transaction or transaction.user_id != user_id:
        return None

    return (
        db.query(models.UserFeedback)
        .filter(
            models.UserFeedback.transaction_id == transaction_id,
            models.UserFeedback.user_id == user_id,
        )
        .first()
    )


def update_user_feedback(
    db: Session,
    feedback_id: int,
    user_feedback_update: schemas.UserFeedbackUpdate,
    user_id: int,
) -> Optional[models.UserFeedback]:
    """Update user feedback (only if owned by the user)."""
    try:
        db_user_feedback = get_user_feedback_by_id(db, feedback_id, user_id)
        if not db_user_feedback:
            return None

        if user_feedback_update.feedback_type is not None:
            allowed_types = {"True Anomaly", "False Anomaly", "Not Sure"}
            if user_feedback_update.feedback_type not in allowed_types:
                return None
            db_user_feedback.feedback_type = user_feedback_update.feedback_type

        if user_feedback_update.comments is not None:
            db_user_feedback.comments = user_feedback_update.comments

        db.commit()
        db.refresh(db_user_feedback)
        return db_user_feedback
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error updating user feedback: {e}")
        return None


def delete_user_feedback(
    db: Session, feedback_id: int, user_id: int
) -> bool:
    """Delete user feedback (only if owned by the user)."""
    try:
        db_user_feedback = get_user_feedback_by_id(db, feedback_id, user_id)
        if not db_user_feedback:
            return False

        db.delete(db_user_feedback)
        db.commit()
        return True
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error deleting user feedback: {e}")
        return False


def list_user_feedbacks(
    db: Session,
    skip: int = 0,
    limit: int = 200,
    user_id: Optional[int] = None,
    transaction_id: Optional[int] = None,
) -> List[models.UserFeedback]:
    """List user feedbacks, optionally filtered by user_id and transaction_id."""
    query = db.query(models.UserFeedback)
    if user_id is not None:
        query = query.filter(models.UserFeedback.user_id == user_id)
    if transaction_id is not None:
        query = query.filter(models.UserFeedback.transaction_id == transaction_id)
    return query.offset(skip).limit(limit).all()


def upsert_quick_user_feedback(
    db: Session,
    user_id: int,
    transaction_id: int,
    feedback_type: str,
    comments: Optional[str] = None,
) -> Optional[models.UserFeedback]:
    """
    Create or update a single quick user-feedback row for a given
    (user_id, transaction_id). Used by the 'Looks Legitimate' / 'Looks Suspicious' buttons.
    """
    try:
        uf = (
            db.query(models.UserFeedback)
            .filter(
                models.UserFeedback.user_id == user_id,
                models.UserFeedback.transaction_id == transaction_id,
            )
            .first()
        )

        if uf:
            uf.feedback_type = feedback_type
            uf.comments = comments
        else:
            uf = models.UserFeedback(
                user_id=user_id,
                transaction_id=transaction_id,
                feedback_type=feedback_type,
                comments=comments,
            )
            db.add(uf)

        db.commit()
        db.refresh(uf)
        return uf
    except SQLAlchemyError as e:
        db.rollback()
        print(f"Error upserting user feedback: {e}")
        return None


# ============================
# DASHBOARD SUMMARY
# ============================

def get_dashboard_summary(db: Session, user_id: int):
    """
    Get dashboard summary data for a specific user.
    - Current month totals + category breakdown
    - Daily timeseries (current month)
    - Latest 4 anomalies (all-time for this user)
    - Latest 4 transactions (all-time for this user)
    """
    from sqlalchemy import func

    try:
        # 1. User info
        user = (
            db.query(
                models.User.id,
                models.User.username,
                models.User.email,
                models.User.is_active,
            )
            .filter(models.User.id == user_id)
            .first()
        )

        if not user:
            return None

        # ---- TIME WINDOWS ----
        now = datetime.utcnow()
        month_start = datetime(now.year, now.month, 1)
        if now.month == 12:
            next_month_start = datetime(now.year + 1, 1, 1)
        else:
            next_month_start = datetime(now.year, now.month + 1, 1)

        total_tx = 0
        total_spent = 0.0
        category_breakdown: dict = {}
        anomaly_count = 0
        recent_anomalies: List[dict] = []
        feedback_list: List[dict] = []
        tx_timeseries: List[dict] = []
        recent_transactions: List[dict] = []

        # --- TRANSACTION SUMMARY (CURRENT MONTH) ---
        tx_summary = (
            db.query(
                func.count(models.Transaction.id).label("total_transactions"),
                func.coalesce(
                    func.sum(models.Transaction.amount), 0
                ).label("total_spending"),
            )
            .filter(
                models.Transaction.user_id == user_id,
                models.Transaction.timestamp >= month_start,
                models.Transaction.timestamp < next_month_start,
            )
            .first()
        )

        if tx_summary:
            total_tx = tx_summary.total_transactions or 0
            total_spent = float(tx_summary.total_spending or 0)

        # --- CATEGORY BREAKDOWN (CURRENT MONTH) ---
        category_data = (
            db.query(
                models.Transaction.category,
                func.sum(models.Transaction.amount).label("total"),
            )
            .filter(
                models.Transaction.user_id == user_id,
                models.Transaction.timestamp >= month_start,
                models.Transaction.timestamp < next_month_start,
                models.Transaction.category.isnot(None),
            )
            .group_by(models.Transaction.category)
            .all()
        )

        category_breakdown = {
            row[0]: float(row[1]) for row in category_data if row[1] is not None
        }

        # --- ANOMALIES SUMMARY (all-time per user) ---
        anomalies_summary = (
            db.query(func.count(models.Anomaly.id).label("total_anomalies"))
            .join(
                models.Transaction,
                models.Transaction.id == models.Anomaly.transaction_id,
            )
            .filter(models.Transaction.user_id == user_id)
            .first()
        )

        if anomalies_summary:
            anomaly_count = anomalies_summary.total_anomalies or 0

        # --- RECENT ANOMALIES (latest 4 for user) ---
        recent_anomaly_records = (
            db.query(
                models.Anomaly.id.label("anomaly_id"),
                models.Transaction.amount,
                models.Transaction.category,
                models.Transaction.timestamp,
                models.Anomaly.description,
            )
            .join(
                models.Transaction,
                models.Transaction.id == models.Anomaly.transaction_id,
            )
            .filter(models.Transaction.user_id == user_id)
            .order_by(models.Anomaly.id.desc())
            .limit(4)
            .all()
        )

        recent_anomalies = [
            {
                "id": a.anomaly_id,
                "amount": float(a.amount) if a.amount is not None else 0.0,
                "category": a.category or "Uncategorized",
                "description": a.description or "No description available",
                "timestamp": a.timestamp.isoformat()
                if getattr(a, "timestamp", None)
                else None,
            }
            for a in recent_anomaly_records
        ]

        # --- RECENT USER FEEDBACK (latest 5) ---
        recent_feedback_rows = (
            db.query(
                models.UserFeedback.id,
                models.UserFeedback.feedback_type,
                models.UserFeedback.comments,
                models.UserFeedback.created_at,
            )
            .filter(models.UserFeedback.user_id == user_id)
            .order_by(models.UserFeedback.created_at.desc())
            .limit(5)
            .all()
        )

        feedback_list = [
            {
                "id": f.id,
                "type": f.feedback_type or "",
                "comment": f.comments or "",
                "created_at": f.created_at.isoformat() if f.created_at else None,
            }
            for f in recent_feedback_rows
        ]

        # --- TRANSACTION TIMESERIES (CURRENT MONTH, DAILY) ---
        timeseries_rows = (
            db.query(
                func.date(models.Transaction.timestamp).label("date"),
                func.sum(models.Transaction.amount).label("total"),
            )
            .filter(
                models.Transaction.user_id == user_id,
                models.Transaction.timestamp >= month_start,
                models.Transaction.timestamp < next_month_start,
            )
            .group_by(func.date(models.Transaction.timestamp))
            .order_by(func.date(models.Transaction.timestamp))
            .all()
        )

        tx_timeseries = [
            {
                "date": row.date.isoformat()
                if hasattr(row.date, "isoformat")
                else str(row.date),
                "total": float(row.total) if row.total is not None else 0.0,
            }
            for row in timeseries_rows
        ]

        # --- RECENT TRANSACTIONS (LATEST 4, ALL-TIME) ---
        recent_tx_rows = (
            db.query(
                models.Transaction.id,
                models.Transaction.category,
                models.Transaction.amount,
                models.Transaction.timestamp,
            )
            .filter(models.Transaction.user_id == user_id)
            .order_by(models.Transaction.timestamp.desc())
            .limit(4)
            .all()
        )

        recent_transactions = [
            {
                "id": t.id,
                "description": "Transaction",  # no description column in model
                "category": t.category or "Uncategorized",
                "amount": float(t.amount) if t.amount is not None else 0.0,
                "date": t.timestamp.isoformat()
                if getattr(t, "timestamp", None)
                else None,
            }
            for t in recent_tx_rows
        ]

        return {
            "user": {
                "id": user.id,
                "name": user.username or "User",
                "email": getattr(user, "email", "") or "",
                "is_active": getattr(user, "is_active", True),
            },
            "transactions_summary": {
                "total_transactions": total_tx,
                "total_spending": total_spent,
                "category_breakdown": category_breakdown,
            },
            "anomalies_summary": {
                "total_anomalies": anomaly_count,
                "recent_anomalies": recent_anomalies,
            },
            "recent_feedback": feedback_list,
            "transactions_timeseries": tx_timeseries,
            "recent_transactions": recent_transactions,
        }

    except Exception as e:
        print(f"Error in get_dashboard_summary: {str(e)}")
        return {
            "user": {"id": user_id, "name": "User", "email": "", "is_active": True},
            "transactions_summary": {},
            "anomalies_summary": {},
            "recent_feedback": [],
            "transactions_timeseries": [],
            "recent_transactions": [],
        }


# ============================
# MONTHLY SPENDING (BAR CHART)
# ============================

def get_monthly_spending_for_year(
    db: Session,
    user_id: int,
    year: int,
) -> List[dict]:
    """
    Return total spending per month for a full calendar year for a user.

    Output: [{ "month": "Jan", "amount": 1234.56 }, ... 12 entries]
    """
    from sqlalchemy import func

    start = datetime(year, 1, 1)
    end = datetime(year + 1, 1, 1)

    rows = (
        db.query(
            func.extract("month", models.Transaction.timestamp).label("month_num"),
            func.coalesce(func.sum(models.Transaction.amount), 0).label("total_amount"),
        )
        .filter(
            models.Transaction.user_id == user_id,
            models.Transaction.timestamp >= start,
            models.Transaction.timestamp < end,
        )
        .group_by("month_num")
        .all()
    )

    month_totals = {int(r.month_num): float(r.total_amount or 0) for r in rows}

    result: List[dict] = []
    for m in range(1, 13):
        dt = datetime(2000, m, 1)
        label = dt.strftime("%b")
        amount = float(month_totals.get(m, 0.0))
        result.append({"month": label, "amount": round(amount, 2)})

    return result


# ============================
# CATEGORY BREAKDOWN RANGES (PIE)
# ============================

def get_category_breakdown_for_range(
    db: Session,
    user_id: int,
    range_key: str,
) -> dict:
    """
    Category breakdown for:
    - this_month
    - last_month
    - last_3_months
    """
    from sqlalchemy import func

    now = datetime.utcnow()

    if range_key == "last_month":
        year = now.year
        month = now.month - 1
        if month == 0:
            month = 12
            year -= 1
        start = datetime(year, month, 1)
        end = datetime(now.year, now.month, 1)
    elif range_key == "last_3_months":
        month = now.month - 2
        year = now.year
        while month <= 0:
            month += 12
            year -= 1
        start = datetime(year, month, 1)
        end = now
    else:
        start = datetime(now.year, now.month, 1)
        end = now

    q = (
        db.query(
            models.Transaction.category,
            func.coalesce(func.sum(models.Transaction.amount), 0).label("total"),
        )
        .filter(
            models.Transaction.user_id == user_id,
            models.Transaction.timestamp >= start,
            models.Transaction.timestamp < end,
        )
        .group_by(models.Transaction.category)
    )

    rows = q.all()

    breakdown: dict = {}
    total_spending = 0.0
    for cat, total in rows:
        amount = float(total or 0.0)
        breakdown[cat or "Uncategorized"] = amount
        total_spending += amount

    return {
        "total_spending": total_spending,
        "category_breakdown": breakdown,
    }


# ============================
# OVERALL DASHBOARD STATS (ALL-TIME)
# ============================

def get_overall_dashboard_stats(db: Session, user_id: int) -> dict:
    """
    Global / all-time stats for the top dashboard cards.
    Used by /dashboard/overall-summary.
    """
    from sqlalchemy import func

    total_transactions = (
        db.query(func.count(models.Transaction.id))
        .filter(models.Transaction.user_id == user_id)
        .scalar()
        or 0
    )

    total_spending = (
        db.query(func.coalesce(func.sum(func.abs(models.Transaction.amount)), 0.0))
        .filter(models.Transaction.user_id == user_id)
        .scalar()
        or 0.0
    )

    total_anomalies = (
        db.query(func.count(models.Anomaly.id))
        .join(
            models.Transaction,
            models.Anomaly.transaction_id == models.Transaction.id,
        )
        .filter(models.Transaction.user_id == user_id)
        .scalar()
        or 0
    )

    total_feedback = (
        db.query(func.count(models.Feedback.id))
        .filter(models.Feedback.user_id == user_id)
        .scalar()
        or 0
    )

    return {
        "total_transactions": int(total_transactions),
        "total_spending": float(total_spending),
        "total_anomalies": int(total_anomalies),
        "total_feedback": int(total_feedback),
    }


# ============================
# WEEKLY SPENDING (NEW)
# ============================

def get_weekly_spending_for_month(
    db: Session, user_id: int, year: int, month: int
) -> List[dict]:
    """
    Return weekly spending for a given month/year for this user.

    Weeks are:
      Week 1: days  1– 7
      Week 2: days  8–14
      Week 3: days 15–21
      Week 4: days 22–28
      Week 5: days 29–end_of_month
    """
    _, last_day = monthrange(year, month)
    month_start = datetime(year, month, 1)
    month_end = datetime(year, month, last_day, 23, 59, 59)

    txs = (
        db.query(models.Transaction)
        .filter(models.Transaction.user_id == user_id)
        .filter(models.Transaction.timestamp >= month_start)
        .filter(models.Transaction.timestamp <= month_end)
        .all()
    )

    if not txs:
        return []

    weeks: dict[int, dict] = {}

    for tx in txs:
        ts = tx.timestamp
        if not ts:
            continue
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.replace(tzinfo=None)

        day = ts.day
        week_num = (day - 1) // 7 + 1  # 1..5
        week_start_day = (week_num - 1) * 7 + 1
        week_end_day = min(week_num * 7, last_day)

        if week_num not in weeks:
            weeks[week_num] = {
                "week_label": f"Week {week_num}",
                "start_date": datetime(year, month, week_start_day).date(),
                "end_date": datetime(year, month, week_end_day).date(),
                "total_amount": 0.0,
            }

        weeks[week_num]["total_amount"] += float(tx.amount or 0.0)

    result: List[dict] = []
    for week_num in sorted(weeks.keys()):
        w = weeks[week_num]
        result.append(
            {
                "week_label": w["week_label"],
                "start_date": w["start_date"].isoformat(),
                "end_date": w["end_date"].isoformat(),
                "total_amount": round(w["total_amount"], 2),
            }
        )

    return result