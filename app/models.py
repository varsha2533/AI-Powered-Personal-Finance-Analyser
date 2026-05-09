from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, JSON, Boolean, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func, text
from sqlalchemy.orm import relationship
from app.db import Base
import uuid

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)

    # Relationships
    transactions = relationship("Transaction", back_populates="user", cascade="all, delete-orphan", lazy='select')
    user_feedbacks = relationship("UserFeedback", back_populates="user", cascade="all, delete-orphan", lazy='select')

    def __repr__(self):
        return f"<User(id={self.id}, username='{self.username}', email='{self.email}')>"

class Transaction(Base):
    __tablename__ = "transactions"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    amount = Column(Float, nullable=False)
    category = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    timestamp_provided = Column(Boolean, default=False, nullable=False)
    data_scope = Column(String, nullable=False, default="user", server_default="user")

    # Relationships
    user = relationship("User", back_populates="transactions", lazy='select')
    explanations = relationship("Explanation", back_populates="transaction", cascade="all, delete-orphan", lazy='select')
    anomalies = relationship("Anomaly", back_populates="transaction", cascade="all, delete-orphan", lazy='select')
    feedbacks = relationship("Feedback", back_populates="transaction", cascade="all, delete-orphan", lazy='select')
    user_feedbacks = relationship("UserFeedback", back_populates="transaction", cascade="all, delete-orphan", lazy='select')

    def __repr__(self):
        return f"<Transaction(id={self.id}, user_id={self.user_id}, amount={self.amount}, category='{self.category}', timestamp={self.timestamp})>"

class Anomaly(Base):
    __tablename__ = "anomalies"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    anomaly_score = Column(Float, nullable=False)
    description = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    data_scope = Column(String, nullable=False, server_default="user")

    transaction = relationship("Transaction", back_populates="anomalies", lazy='select')

    def __repr__(self):
        return f"<Anomaly(id={self.id}, transaction_id={self.transaction_id}, anomaly_score={self.anomaly_score}, description='{self.description}')>"

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    feedback_text = Column(String, nullable=False)
    is_anomaly_correct = Column(Boolean, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    transaction = relationship("Transaction", back_populates="feedbacks", lazy='select')

    def __repr__(self):
        return f"<Feedback(id={self.id}, transaction_id={self.transaction_id}, is_anomaly_correct={self.is_anomaly_correct})>"

class UserFeedback(Base):
    __tablename__ = "user_feedback"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    feedback_type = Column(String, nullable=False)  # 'True Anomaly', 'False Anomaly', 'Not Sure'
    comments = Column(String, nullable=True)  # Optional text field for user comments
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    transaction = relationship("Transaction", back_populates="user_feedbacks", lazy='select')
    user = relationship("User", back_populates="user_feedbacks", lazy='select')

    def __repr__(self):
        return f"<UserFeedback(id={self.id}, transaction_id={self.transaction_id}, user_id={self.user_id}, feedback_type='{self.feedback_type}')>"

class Explanation(Base):
    __tablename__ = "explanations"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    model_type = Column(String, nullable=False)  # 'SHAP' or 'LIME'
    explanation_data = Column(JSON, nullable=False)
    natural_language_explanation = Column(String, nullable=True)  # Human-readable explanation
    source = Column(String, nullable=False, default="Template")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    transaction = relationship("Transaction", back_populates="explanations", lazy='select')

    def __repr__(self):
        return f"<Explanation(id={self.id}, transaction_id={self.transaction_id}, model_type='{self.model_type}')>"
    
# ============================================================
# ML SCHEMA MODELS (under schema 'ml')
# ============================================================

class TrainingTransaction(Base):
    __tablename__ = "training_transactions"
    __table_args__ = {"schema": "ml"}

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=True)
    amount = Column(Float, nullable=False)
    category = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    is_anomalous = Column(Boolean, default=False, nullable=False)

    def __repr__(self):
        return f"<TrainingTransaction(id={self.id}, amount={self.amount}, category='{self.category}')>"


class TrainingAnomaly(Base):
    __tablename__ = "training_anomalies"
    __table_args__ = {"schema": "ml"}

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("ml.training_transactions.id"), nullable=False)
    anomaly_score = Column(Float, nullable=False)
    explanation = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    def __repr__(self):
        return f"<TrainingAnomaly(id={self.id}, transaction_id={self.transaction_id}, anomaly_score={self.anomaly_score})>"


class ModelRegistry(Base):
    __tablename__ = "model_registry"
    __table_args__ = {"schema": "ml"}

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String, nullable=False)
    version = Column(String, nullable=False)
    trained_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    optimized_threshold = Column(Float, nullable=True)
    metrics = Column(JSON, nullable=True)

    def __repr__(self):
        return f"<ModelRegistry(model_name='{self.model_name}', version='{self.version}')>"