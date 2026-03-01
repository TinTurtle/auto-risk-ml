"""
Drift → retrain → deploy decision logic. Reads config and drift_metrics, triggers retrain and promotion.
"""
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_config() -> Dict[str, Any]:
    import yaml
    config_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def get_latest_drift_from_db(db_session_getter: Optional[Callable] = None) -> Optional[Dict[str, Any]]:
    """Return latest drift_metrics row from SQLite (max_psi, severity, etc.)."""
    if db_session_getter is None:
        try:
            from db.session import SessionLocal
            def _get():
                db = SessionLocal()
                try:
                    return db
                finally:
                    pass
            db_session_getter = _get
        except Exception:
            return None
    try:
        from db.models import DriftMetric
        db = db_session_getter()
        try:
            row = db.query(DriftMetric).order_by(DriftMetric.created_at.desc()).first()
            if row is None:
                return None
            return {
                "max_psi": row.max_psi,
                "severity": row.severity,
                "window_size": row.window_size,
                "created_at": row.created_at.isoformat() if hasattr(row.created_at, "isoformat") else str(row.created_at),
            }
        finally:
            db.close()
    except Exception as e:
        logger.warning("Could not read drift from DB: %s", e)
        return None


def should_trigger_retrain(
    latest_drift: Optional[Dict[str, Any]],
    psi_threshold: float = 0.2,
    window_confirmations: int = 3,
    db_session_getter: Optional[Callable] = None,
) -> bool:
    """
    True if we should run retraining (e.g. N consecutive windows above threshold).
    Simplified: if latest_drift has severity significant_drift or moderate_drift above threshold, trigger.
    For consecutive confirmations we'd need to query last N rows; here we use single latest.
    """
    if latest_drift is None:
        return False
    if latest_drift.get("max_psi") is None:
        return False
    if latest_drift["max_psi"] < psi_threshold:
        return False
    if window_confirmations > 1 and db_session_getter:
        try:
            from db.models import DriftMetric
            db = db_session_getter()
            try:
                rows = db.query(DriftMetric).order_by(DriftMetric.created_at.desc()).limit(window_confirmations).all()
                if len(rows) < window_confirmations:
                    return False
                if not all(r.max_psi >= psi_threshold for r in rows):
                    return False
            finally:
                db.close()
        except Exception:
            pass
    return True


def check_drift_and_retrain(
    run_drift_fn: Optional[Callable] = None,
    run_retrain_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    High-level: optionally run drift, decide retrain, run retrain, evaluate and promote.
    Used by scripts/run_pipeline.py and DAG. If run_drift_fn not provided, uses DB latest.
    """
    config = _load_config()
    drift_cfg = config.get("drift", {})
    model_cfg = config.get("model", {})

    psi_threshold = drift_cfg.get("psi_threshold", 0.2)
    window_confirmations = drift_cfg.get("window_confirmations", 3)

    if run_drift_fn:
        run_drift_fn()
    latest = get_latest_drift_from_db()

    trigger = should_trigger_retrain(latest, psi_threshold=psi_threshold, window_confirmations=window_confirmations)
    result = {"drift_latest": latest, "trigger_retrain": trigger, "retrain_run": None, "promoted": False}

    if not trigger:
        return result

    if run_retrain_fn:
        try:
            train_result = run_retrain_fn()
            result["retrain_run"] = train_result
            # Promotion is done inside run_retrain (compare OTV, overwrite production checkpoint)
            result["promoted"] = True
        except Exception as e:
            logger.exception("Retrain or promote failed: %s", e)
    return result
