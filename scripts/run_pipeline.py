#!/usr/bin/env python3
"""Entrypoint: full pipeline — drift check -> decide -> retrain -> evaluate -> promote."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from src.utils.logger import get_logger
from db.session import SessionLocal, init_db
from db.models import DriftMetric, Request

logger = get_logger(__name__)

DRIFT_SUMMARY_PATH = ROOT / "outputs" / "sliding_window_drift.json"


def _load_config() -> dict:
    config_path = ROOT / "configs" / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def _run_drift_check() -> None:
    from scripts.run_drift_check import main as drift_main
    drift_main()


def _read_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to read drift summary: %s", e)
        return None


def _get_latest_drift_from_db() -> dict | None:
    init_db()
    db = SessionLocal()
    try:
        row = db.query(DriftMetric).order_by(DriftMetric.created_at.desc()).first()
        if row is None:
            return None
        return {
            "max_psi": row.max_psi,
            "severity": row.severity,
            "window_size": row.window_size,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
    finally:
        db.close()


def _get_request_count() -> int:
    init_db()
    db = SessionLocal()
    try:
        return db.query(Request).count()
    finally:
        db.close()


def _run_retrain() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_retrain.py")],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=True,
    )


def main() -> int:
    config = _load_config()
    drift_cfg = config.get("drift", {})

    psi_threshold = drift_cfg.get("psi_threshold", 0.2)
    min_samples = drift_cfg.get("min_samples_before_drift", 100)

    _run_drift_check()

    request_count = _get_request_count()
    if request_count < min_samples:
        logger.info("Drift cannot be evaluated yet: request_count=%d < %d.", request_count, min_samples)
        return 0

    summary = _read_summary(DRIFT_SUMMARY_PATH)
    max_psi = None
    if summary and summary.get("max_psi") is not None:
        max_psi = summary.get("max_psi")
        severity = summary.get("severity")
        logger.info("Drift summary: max_psi=%.4f severity=%s", max_psi, severity)
    else:
        latest = _get_latest_drift_from_db()
        if latest:
            max_psi = latest.get("max_psi")
            logger.info("Drift from DB: max_psi=%.4f severity=%s", max_psi, latest.get("severity"))

    if max_psi is None:
        logger.info("No drift metrics available; skipping retrain.")
        return 0

    if max_psi < psi_threshold:
        logger.info("No significant drift; skipping retrain. max_psi=%.4f threshold=%.2f", max_psi, psi_threshold)
        return 0

    logger.info("Significant drift; triggering retrain. max_psi=%.4f threshold=%.2f", max_psi, psi_threshold)
    _run_retrain()
    return 0


if __name__ == "__main__":
    sys.exit(main())
