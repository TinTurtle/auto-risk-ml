"""Utilities for clearing runtime logs while preserving baseline artifacts."""
from pathlib import Path
from typing import Iterable

from db.session import SessionLocal, init_db
from db.models import DriftMetric, Prediction, Request, RetrainRun
from src.utils.logger import get_logger

logger = get_logger(__name__)

RUNTIME_CLEAN_PATHS = [
    Path("outputs/drift_status.json"),
    Path("outputs/sliding_window_drift.json"),
    Path("data/drifted_cohort_labeled.csv"),
]


def _remove_runtime_files(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            if path.exists():
                path.unlink()
        except Exception as exc:
            logger.warning("Failed to remove runtime file %s: %s", path, exc)


def reset_runtime_state(remove_files: bool = True) -> None:
    """Delete runtime logs and derived tables without touching baseline data."""
    init_db()
    db = SessionLocal()
    try:
        for model in (Prediction, Request, DriftMetric, RetrainRun):
            db.query(model).delete()
        db.commit()
    finally:
        db.close()
    if remove_files:
        _remove_runtime_files(RUNTIME_CLEAN_PATHS)
