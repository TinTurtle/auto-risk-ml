"""SQLAlchemy models for SQLite: requests, predictions, drift_metrics."""
from datetime import datetime
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, Boolean
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Request(Base):
    """Prediction input (one row per API request with feature payload)."""
    __tablename__ = "requests"
    id = Column(Integer, primary_key=True, autoincrement=True)
    payload = Column(Text, nullable=True)  # JSON string of feature dict
    created_at = Column(DateTime, default=datetime.utcnow)
    cohort_id = Column(String(64), nullable=True, index=True)
    predictions = relationship("Prediction", back_populates="request")


class Prediction(Base):
    """Prediction output: risk_score, decision, model_version, timestamp."""
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(Integer, ForeignKey("requests.id"), nullable=True)
    risk_score = Column(Float, nullable=False)
    decision = Column(String(64), nullable=True)
    model_version = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    request = relationship("Request", back_populates="predictions")


class DriftMetric(Base):
    """Snapshot of drift metrics (window index, max PSI, severity)."""
    __tablename__ = "drift_metrics"
    id = Column(Integer, primary_key=True, autoincrement=True)
    window_index = Column(Integer, nullable=True)
    max_psi = Column(Float, nullable=False)
    severity = Column(String(32), nullable=True)  # no_drift, moderate_drift, significant_drift
    window_size = Column(Integer, nullable=True)
    request_count = Column(Integer, nullable=True)
    window_start = Column(DateTime, nullable=True)
    window_end = Column(DateTime, nullable=True)
    cohort_id = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class RetrainRun(Base):
    """History of automated retraining runs and promotion decisions."""
    __tablename__ = "retrain_runs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    drift_max_psi = Column(Float, nullable=True)
    drift_severity = Column(String(32), nullable=True)
    status = Column(String(32), nullable=True)  # success, failed, skipped
    promoted = Column(Boolean, nullable=True)
    old_checkpoint = Column(String(256), nullable=True)
    new_checkpoint = Column(String(256), nullable=True)
    cohort_id = Column(String(64), nullable=True)
    cohort_size = Column(Integer, nullable=True)
    cohort_weight = Column(Float, nullable=True)
    max_psi_at_trigger = Column(Float, nullable=True)
    mlflow_run_id = Column(String(128), nullable=True)
    mlflow_model_version = Column(String(64), nullable=True)
    metrics_json = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class RequestOutcome(Base):
    """Labeled outcomes for prior requests (used to retrain with fresh data)."""
    __tablename__ = "request_outcomes"
    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(Integer, ForeignKey("requests.id"), nullable=False, index=True)
    risk_score = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
