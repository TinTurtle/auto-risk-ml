"""Helpers for persisting drifted cohorts and marking request rows."""
from datetime import datetime
from typing import Optional

from db.models import Request
from sqlalchemy.orm import Session


def compute_cohort_id(timestamp: Optional[datetime] = None, prefix: str = "drift") -> str:
    ts = (timestamp or datetime.utcnow()).strftime("%Y%m%d_%H%M")
    return f"{prefix}_{ts}"


def mark_drifted_requests(
    db_session: Session,
    cohort_id: str,
    window_start: Optional[datetime] = None,
    window_end: Optional[datetime] = None,
) -> int:
    query = db_session.query(Request)
    if window_start:
        query = query.filter(Request.created_at >= window_start)
    if window_end:
        query = query.filter(Request.created_at <= window_end)
    updated = query.update({Request.cohort_id: cohort_id}, synchronize_session=False)
    return updated
