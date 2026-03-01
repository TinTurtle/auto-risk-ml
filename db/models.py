"""SQLAlchemy models for SQLite: requests, predictions, drift_metrics."""
from datetime import datetime
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Request(Base):
    """Prediction input (one row per API request with feature payload)."""
    __tablename__ = "requests"
    id = Column(Integer, primary_key=True, autoincrement=True)
    payload = Column(Text, nullable=True)  # JSON string of feature dict
    created_at = Column(DateTime, default=datetime.utcnow)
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
    created_at = Column(DateTime, default=datetime.utcnow)
