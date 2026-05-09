from pydantic import BaseModel, Field, validator, ConfigDict, EmailStr
from typing import Optional, List, Dict, Any
from datetime import datetime


# ============================
# USERS
# ============================

class UserBase(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, description="Unique username", example="john_doe")
    email: str = Field(..., description="Unique email address", example="john@example.com")


class UserCreate(UserBase):
    password: str = Field(..., min_length=8, description="Plain text password (will be hashed)", example="securepass123")


class UserUpdate(BaseModel):
    username: Optional[str] = Field(None, min_length=3, max_length=50, description="Username to update")
    email: Optional[str] = Field(None, description="Email to update")
    password: Optional[str] = Field(None, min_length=8, description="New password (will be hashed)")
    is_active: Optional[bool] = Field(None, description="Account active status")


class UserRead(UserBase):
    id: int = Field(..., example=1)
    created_at: datetime = Field(..., example="2024-06-01T12:00:00Z")
    is_active: bool = Field(..., example=True)
    transactions_count: int = Field(0, example=0, description="Number of user transactions")
    model_config = ConfigDict(from_attributes=True)


class UserLogin(BaseModel):
    username: str = Field(..., description="Username for login", example="john_doe")
    password: str = Field(..., description="Password for login", example="securepass123")


class UserInDB(UserBase):
    id: int
    hashed_password: str
    created_at: datetime
    is_active: bool

    model_config = ConfigDict(from_attributes=True)


# ============================
# EXPLANATIONS
# ============================

class ExplanationBase(BaseModel):
    model_type: str = Field(..., description="Explanation model type (SHAP or LIME)", example="SHAP")
    explanation_data: dict = Field(..., description="Explanation data as a dictionary", example={"feature": "amount", "value": 100})
    natural_language_explanation: Optional[str] = Field(
        None,
        description="Human-readable explanation in natural language",
        example="The transaction amount contributed 0.045 to the anomaly detection.",
    )
    source: str = "Template"


class ExplanationCreate(ExplanationBase):
    transaction_id: int = Field(..., description="ID of the related transaction", example=1)


class ExplanationRead(ExplanationBase):
    id: int = Field(..., example=1)
    transaction_id: int = Field(..., example=1)
    created_at: datetime = Field(..., example="2024-06-01T12:00:00Z")

    model_config = ConfigDict(from_attributes=True)


# ============================
# ANOMALIES
# ============================

class AnomalyBase(BaseModel):
    anomaly_score: float = Field(..., description="Anomaly score", example=0.95)
    description: str = Field(..., description="Description of the anomaly", example="Unusually high transaction")


class AnomalyCreate(AnomalyBase):
    transaction_id: int = Field(..., description="ID of the related transaction", example=1)


class AnomalyRead(AnomalyBase):
    id: int = Field(..., example=1)
    transaction_id: int = Field(..., example=1)
    created_at: datetime = Field(..., example="2024-06-01T12:00:00Z")

    model_config = ConfigDict(from_attributes=True)


# ============================
# FEEDBACK
# ============================

class FeedbackBase(BaseModel):
    feedback_text: str = Field(..., description="User feedback text", example="This is not an anomaly.")
    is_anomaly_correct: bool = Field(..., description="Whether the anomaly detection was correct", example=True)


class FeedbackCreate(FeedbackBase):
    transaction_id: int = Field(..., description="ID of the related transaction", example=1)


class FeedbackRead(FeedbackBase):
    id: int = Field(..., example=1)
    transaction_id: int = Field(..., example=1)
    created_at: datetime = Field(..., example="2024-06-01T12:00:00Z")

    model_config = ConfigDict(from_attributes=True)


# ============================
# USER FEEDBACK (MANUAL LABELLING)
# ============================

class UserFeedbackBase(BaseModel):
    transaction_id: int = Field(..., description="ID of the transaction being feedbacked", example=1)
    feedback_type: str = Field(..., description="Type of feedback", example="True Anomaly")
    comments: Optional[str] = Field(
        None,
        description="Optional comments from the user",
        example="This transaction seems unusual for my spending pattern",
    )


class UserFeedbackCreate(UserFeedbackBase):
    @validator("feedback_type")
    @classmethod
    def validate_feedback_type(cls, v):
        allowed_types = {"True Anomaly", "False Anomaly", "Not Sure"}
        if v not in allowed_types:
            raise ValueError(f"Feedback type '{v}' is not allowed. Allowed types: {allowed_types}")
        return v


class UserFeedbackUpdate(BaseModel):
    feedback_type: Optional[str] = Field(None, description="Type of feedback to update")
    comments: Optional[str] = Field(None, description="Comments to update")


class UserFeedbackRead(UserFeedbackBase):
    id: int = Field(..., example=1)
    user_id: int = Field(..., example=1)
    created_at: datetime = Field(..., example="2024-06-01T12:00:00Z")

    model_config = ConfigDict(from_attributes=True)


# ============================
# TRANSACTIONS
# ============================

class TransactionBase(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount, must be positive", example=150.0)
    category: str = Field(..., min_length=1, description="Transaction category", example="Groceries")


class TransactionCreate(TransactionBase):
    timestamp: Optional[datetime] = None

    @validator("category")
    @classmethod
    def category_whitelist(cls, v):
        allowed = {
            "Groceries",
            "Utilities",
            "Rent",
            "Dining",
            "Travel",
            "Healthcare",
            "Education",
            "Entertainment",
            "Shopping",
            "Transport",
        }
        # Map alias
        if v == "Transportation":
            return "Transport"
        if v not in allowed:
            raise ValueError(f"Category '{v}' is not allowed. Allowed categories: {allowed}")
        return v


class TransactionRead(TransactionBase):
    user_id: int = Field(..., example=1)
    id: int = Field(..., example=1)
    timestamp: datetime = Field(..., example="2024-06-01T12:00:00Z")
    explanations_count: int = Field(0, example=0, description="Number of explanations")
    anomalies_count: int = Field(0, example=0, description="Number of anomalies")
    feedbacks_count: int = Field(0, example=0, description="Number of feedbacks")

    model_config = ConfigDict(from_attributes=True)


# ============================
# ML RETRAINING
# ============================

class MLRetrainRequest(BaseModel):
    """Request schema for ML model retraining"""

    force_retrain: bool = False
    include_data_generation: bool = True
    include_data_preparation: bool = True
    include_model_training: bool = True
    include_model_versioning: bool = True
    notes: Optional[str] = None


class MLRetrainResponse(BaseModel):
    """Response schema for ML model retraining"""

    status: str
    execution_time_seconds: float
    start_time: str
    end_time: str
    new_model_version: Optional[str] = None
    message: str
    pipeline_results: Dict[str, Any]
    error: Optional[str] = None


class MLRetrainStatus(BaseModel):
    """Status schema for ML retraining operations"""

    is_retraining: bool
    current_step: Optional[str] = None
    progress_percentage: Optional[float] = None
    estimated_completion: Optional[str] = None
    last_retrain: Optional[Dict[str, Any]] = None


# ============================
# DASHBOARD SCHEMAS (NEW)
# ============================

class DashboardUserMini(BaseModel):
    id: int
    name: str
    email: str
    is_active: bool = True

    model_config = ConfigDict(from_attributes=True)


class DashboardRecentTransaction(BaseModel):
    id: int
    description: str
    category: str
    amount: float
    date: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class DashboardRecentAnomaly(BaseModel):
    id: int
    amount: float
    category: str
    description: str
    timestamp: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class DashboardTransactionsSummary(BaseModel):
    total_transactions: int
    total_spending: float
    category_breakdown: Dict[str, float] = {}

    model_config = ConfigDict(from_attributes=True)


class DashboardAnomaliesSummary(BaseModel):
    total_anomalies: int
    recent_anomalies: List[DashboardRecentAnomaly] = []

    model_config = ConfigDict(from_attributes=True)


class DashboardFeedbackItem(BaseModel):
    id: int
    type: str
    comment: str
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class DashboardTimeseriesPoint(BaseModel):
    date: str
    total: float

    model_config = ConfigDict(from_attributes=True)


class DashboardSummary(BaseModel):
    """
    Used as response_model for /dashboard/summary
    and matches the structure returned by crud.get_dashboard_summary.
    """
    user: DashboardUserMini
    transactions_summary: DashboardTransactionsSummary
    anomalies_summary: DashboardAnomaliesSummary
    recent_feedback: List[DashboardFeedbackItem] = []
    transactions_timeseries: List[DashboardTimeseriesPoint] = []
    recent_transactions: List[DashboardRecentTransaction] = []

    model_config = ConfigDict(from_attributes=True)