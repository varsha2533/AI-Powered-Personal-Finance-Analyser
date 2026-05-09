# app/main.py
# ================================
# MAIN API — ML ENABLED, NO WORKER
# ================================

import os
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel
from dotenv import load_dotenv
from pathlib import Path

from app import crud, models, schemas
from app.db import SessionLocal, engine
from app.api_routes import get_current_user


# =====================================
# API PROCESS CONFIGURATION & LOGGING
# =====================================
os.environ["APP_PROCESS_ROLE"] = "api"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("app.main")
logger.info("API process initialized (ML enabled, no worker)")


# ============================
# LOAD ENVIRONMENT VARIABLES
# ============================
try:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path, override=False)
except Exception:
    pass


# ============================
# FASTAPI APPLICATION
# ============================
app = FastAPI(
    title="AI Powered Personal Finance Analyzer API",
    description="API for personal finance analysis with integrated ML + explainability",
    version="2.0",
)

# Create DB tables if not existing
models.Base.metadata.create_all(bind=engine)

# CORS
origins = [
    "http://localhost:3000",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================
# DB Dependency
# ============================
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ============================
# BASIC ENDPOINTS
# ============================
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "API running",
        "version": "2.0",
        "ml_status": "enabled",
    }


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "ml_enabled": True,
    }


# ============================
# TRANSACTIONS CRUD
# ============================

class TransactionDetailsResponse(BaseModel):
    items: List[schemas.TransactionRead]

@app.get(
    "/transactions/details",
    response_model=TransactionDetailsResponse,
    tags=["Transactions"],
    summary="Get details for multiple transactions by IDs"
)
async def get_transactions_details(
    ids: str = Query(..., description="Comma-separated list of transaction IDs"),
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Parse and validate IDs
    id_list = []
    for part in ids.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            id_list.append(int(part))
        except ValueError:
            continue
    
    id_list = list(set(id_list))  # Remove duplicates
    
    if not id_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid transaction IDs provided"
        )
    
    # Fetch transactions
    transactions = []
    for tx_id in id_list:
        tx = crud.get_transaction_by_id_for_user(db, tx_id, current_user.id)
        if tx:
            transactions.append(tx)
    
    return {"items": transactions}

@app.post("/transactions/", response_model=schemas.TransactionRead, tags=["Transactions"])
async def create_transaction(
    transaction: schemas.TransactionCreate,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        tx = crud.create_transaction(db, transaction, current_user.id)
        if not tx:
            raise HTTPException(status_code=400, detail="Failed to create transaction")
        return tx
    except Exception as e:
        logger.error(f"Error creating transaction: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/transactions", response_model=List[schemas.TransactionRead], tags=["Transactions"])
async def list_transactions(
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return crud.list_transactions(db, user_id=current_user.id, limit=50)


@app.get("/transactions/{transaction_id}", response_model=schemas.TransactionRead, tags=["Transactions"])
async def get_transaction(
    transaction_id: int,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    tx = crud.get_transaction_by_id_for_user(db, transaction_id, current_user.id)
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return tx


@app.delete(
    "/transactions/{transaction_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Transactions"],
)
async def delete_transaction(
    transaction_id: int,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ok = crud.delete_transaction_and_related(db, transaction_id, current_user.id)
    if not ok:
        raise HTTPException(status_code=404, detail="Transaction not found or not owned by user")
    return None


# ============================
# EXPLANATIONS
# ============================
@app.get(
    "/explanations",
    response_model=List[schemas.ExplanationRead],
    tags=["Explanations"],
)
def list_explanations(
    skip: int = 0,
    limit: int = 100,
    transaction_id: Optional[int] = None,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Raw explanations API (mainly for debugging / admin).
    """
    return crud.list_explanations(
        db,
        skip=skip,
        limit=limit,
        transaction_id=transaction_id,
        user_id=current_user.id,
    )


def build_ui_explanation_from_db(expl) -> Dict[str, Any]:
    """
    Convert the stored Explanation row into the simple shape
    expected by the frontend:

      {
        "primaryFactors": [...],
        "secondaryFactors": [...],
        "recommendation": "..."
      }
    """
    data = expl.explanation_data or {}
    rule_block = data.get("rule_based") or {}
    flags = rule_block.get("rule_flags") or []

    primary: List[str] = []
    secondary: List[str] = []

    for flag in flags:
        if flag == "HIGH_CATEGORY_P99":
            primary.append(
                "This amount is extremely higher than your usual spending in this category."
            )
        elif flag == "HIGH_CATEGORY_P95":
            primary.append(
                "This amount is higher than your typical spending in this category."
            )
        elif flag == "HIGH_VALUE_AT_NIGHT":
            primary.append(
                "This is a high-value transaction made late at night, which is unusual for you."
            )
        elif flag == "ESSENTIAL_NIGHT_SPEND":
            secondary.append(
                "Essential category spending at night is unusual for your pattern."
            )
        elif flag == "ESSENTIAL_HIGH_VALUE":
            secondary.append(
                "This is a large spend in an essential category compared to your history."
            )

    # Fallback if no specific flags
    if not primary and not secondary:
        primary.append(
            "This transaction stands out compared to your usual amounts, categories, or timings."
        )

    recommendation = (
        expl.natural_language_explanation
        or "Please review this transaction once to make sure it is legitimate."
    )

    return {
        "primaryFactors": primary,
        "secondaryFactors": secondary,
        "recommendation": recommendation,
    }


@app.get(
    "/transactions/{transaction_id}/explanation",
    tags=["Explanations"],
)
def get_transaction_explanation(
    transaction_id: int,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Return the stored SHAP + NLP explanation for a single transaction.

    Used by:
      - TransactionSummary
      - AnomalyReview (Risk Alerts)

    It reuses the *one* upserted explanation row created by /ml/predict_and_save.
    """

    # 1) Make sure this transaction belongs to the current user
    tx = crud.get_transaction_by_id_for_user(db, transaction_id, current_user.id)
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found")

    # 2) Get the latest explanation for this tx + user + model
    expl = crud.get_latest_explanation_for_tx_model_user(
        db=db,
        transaction_id=transaction_id,
        user_id=current_user.id,
        model_type="XGB_V7_SHAP_RULES",
    )

    if not expl:
        raise HTTPException(status_code=404, detail="No stored explanation available")

    # 3) Convert to simple UI structure
    return build_ui_explanation_from_db(expl)

# ============================
# ANOMALIES
# ============================
@app.get("/anomalies", response_model=List[schemas.AnomalyRead], tags=["Anomalies"])
def list_anomalies(
    skip: int = 0,
    limit: int = 100,
    transaction_id: Optional[int] = None,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return crud.list_anomalies(db, skip=skip, limit=limit, transaction_id=transaction_id, user_id=current_user.id)


# ============================
# FEEDBACK (OLD – OPTIONAL)
# ============================
@app.post("/feedbacks", response_model=schemas.FeedbackRead, tags=["Feedbacks"])
def create_feedback(
    feedback: schemas.FeedbackCreate,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return crud.create_feedback(db, feedback, current_user.id)


@app.get("/feedbacks", response_model=List[schemas.FeedbackRead], tags=["Feedbacks"])
def list_feedbacks(
    skip: int = 0,
    limit: int = 200,
    transaction_id: Optional[int] = None,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Return all feedback rows for the current user.
    Optionally filter by transaction_id.
    """
    return crud.list_feedbacks(
        db=db,
        skip=skip,
        limit=limit,
        transaction_id=transaction_id,
        user_id=current_user.id,
    )


# ============================
# QUICK USER FEEDBACK (BUTTONS)
# ============================

class QuickFeedbackRequest(BaseModel):
    transaction_id: int
    model_is_anomaly: bool
    user_thinks_anomalous: bool  # true if user clicks "Looks Suspicious"


@app.post("/user-feedback/quick-label", tags=["UserFeedback"])
def quick_user_feedback(
    payload: QuickFeedbackRequest,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Used by:
    - Looks Legitimate
    - Looks Suspicious

    ALWAYS writes a UserFeedback row (upsert) so we know this
    transaction has been reviewed at least once.
    """

    tx = crud.get_transaction_by_id_for_user(db, payload.transaction_id, current_user.id)
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found for user")

    # Determine feedback label (now covers all 4 combos)
    if payload.user_thinks_anomalous:
        # User clicked "Looks Suspicious"
        feedback_type = "True Anomaly" if payload.model_is_anomaly else "True Anomaly"
    else:
        # User clicked "Looks Legitimate"
        if payload.model_is_anomaly:
            feedback_type = "False Anomaly"
        else:
            # Model + user both think normal → still mark as reviewed
            feedback_type = "Reviewed Normal"

    # Nice human-readable comments
    if payload.model_is_anomaly and payload.user_thinks_anomalous:
        comments = "Model flagged anomaly and user confirmed it (true positive)."
    elif payload.model_is_anomaly and not payload.user_thinks_anomalous:
        comments = "Model flagged anomaly but user says normal (false positive)."
    elif not payload.model_is_anomaly and payload.user_thinks_anomalous:
        comments = "Model said normal but user thinks suspicious (missed anomaly)."
    else:
        comments = "Model and user both think this transaction is normal (reviewed)."

    fb = crud.upsert_quick_user_feedback(
        db=db,
        user_id=current_user.id,
        transaction_id=payload.transaction_id,
        feedback_type=feedback_type,
        comments=comments,
    )

    if not fb:
        raise HTTPException(status_code=400, detail="Failed to save user feedback")

    return {
        "status": "ok",
        "feedback_id": fb.id,
        "feedback_type": fb.feedback_type,
        "comments": fb.comments,
    }


@app.get(
    "/user-feedback/transaction/{transaction_id}",
    response_model=schemas.UserFeedbackRead,
    tags=["UserFeedback"],
)
def get_user_feedback_for_transaction(
    transaction_id: int,
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Return the (single) user feedback row for this transaction, if it exists.
    Used by TransactionSummary to decide whether to show feedback buttons or
    a 'Reviewed' state.
    """
    uf = crud.get_user_feedback_by_transaction(
        db=db,
        transaction_id=transaction_id,
        user_id=current_user.id,
    )
    if not uf:
        raise HTTPException(status_code=404, detail="No user feedback found for this transaction")
    return uf


# ============================
# WEEKLY SPENDING
# ============================

@app.get("/dashboard/weekly-spending", tags=["Dashboard"])
def get_weekly_spending(
    year: int = Query(..., description="Year for the weekly spending data"),
    month: int = Query(..., ge=1, le=12, description="Month (1-12) for the weekly spending data"),
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Returns weekly spending for the given month/year for the current user.
    """
    return crud.get_weekly_spending_for_month(db, current_user.id, year, month)

# ============================
# DASHBOARD SUMMARY
# ============================
@app.get("/dashboard/summary", tags=["Dashboard"])
async def get_dashboard_summary(
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return crud.get_dashboard_summary(db, current_user.id)
from fastapi import Query, Depends
from sqlalchemy.orm import Session
from app import crud, schemas
# get_current_user, get_db should already be imported

@app.get("/dashboard/overall-summary", tags=["Dashboard"])
def get_overall_summary(
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Global / all-time stats for top dashboard cards.
    """
    return crud.get_overall_dashboard_stats(db, current_user.id)

# ============================
# INCLUDE AUTH + TRANSACTION ROUTES
# ============================
from app.api_routes import auth_router
from fastapi import APIRouter

transaction_router = APIRouter(prefix="", tags=["Transactions"])

transaction_router.post("/transactions/", status_code=201)(create_transaction)
transaction_router.get("/transactions/")(list_transactions)
transaction_router.get("/transactions/{transaction_id}")(get_transaction)
transaction_router.delete("/transactions/{transaction_id}")(delete_transaction)

app.include_router(auth_router)
app.include_router(transaction_router)


# ============================
# ML ROUTER
# ============================
from app.optimized_model.router import router as optimized_model_router
app.include_router(optimized_model_router)

logger.info("ML router mounted")


# ============================
# CACHE STUB
# ============================
async def invalidate_user_dashboard_caches(user_id: int):
    return None

from fastapi import Query
# ... existing imports ...

from app import crud, models, schemas
# make sure get_current_user and get_db are already imported

# ...

@app.get("/dashboard/monthly-spending", tags=["Dashboard"])
def get_monthly_spending(
    year: int = Query(..., ge=1970, le=2100),
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Total spending per month for the given year for the current user.
    """
    return crud.get_monthly_spending_for_year(db, current_user.id, year)


@app.get("/dashboard/category-breakdown", tags=["Dashboard"])
def get_category_breakdown(
    range: str = Query("this_month", regex="^(this_month|last_month|last_3_months)$"),
    current_user: schemas.UserInDB = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Category spending breakdown for a given time range:
    - this_month
    - last_month
    - last_3_months
    """
    return crud.get_category_breakdown_for_range(db, current_user.id, range)