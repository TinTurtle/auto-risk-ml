#!/usr/bin/env python3
"""Entrypoint: orchestrate drift detection + cohort retrain when labels exist."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from src.utils.logger import get_logger
from db.session import SessionLocal, init_db
from db.models import DriftMetric

logger = get_logger(__name__)

DRIFT_CHECK_SCRIPT = ROOT / "scripts" / "run_drift_check.py"
RETRAIN_SCRIPT = ROOT / "scripts" / "run_retrain.py"


def _load_config() -> dict:
    config_path = ROOT / "configs" / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def _run_drift_check() -> None:
    subprocess.run([sys.executable, str(DRIFT_CHECK_SCRIPT)], cwd=ROOT, check=True)


def _read_drift_status(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        import json

        with open(path) as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Failed to read drift status %s: %s", path, exc)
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
            "request_count": row.request_count,
            "window_start": row.window_start.isoformat() if row.window_start else None,
            "window_end": row.window_end.isoformat() if row.window_end else None,
            "cohort_id": row.cohort_id,
            "updated_at": row.created_at.isoformat() if row.created_at else None,
        }
    finally:
        db.close()


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as f:
        header = next(f, None)
        if header is None:
            return 0
        return sum(1 for _ in f)


def _run_retrain(env_extra: dict[str, object]) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    for key, value in env_extra.items():
        if value is None:
            continue
        env[key] = str(value)
    subprocess.run([sys.executable, str(RETRAIN_SCRIPT)], cwd=ROOT, env=env, check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run drift check and retraining controller.")
    parser.add_argument("--skip-drift-check", action="store_true", help="Skip running run_drift_check.py if it ran externally.")
    args = parser.parse_args(argv)

    config = _load_config()
    drift_cfg = config.get("drift", {})
    cohort_cfg = config.get("cohort", {})
    pipeline_cfg = config.get("pipeline", {})

    status_path = Path(pipeline_cfg.get("drift_status_path", "outputs/drift_status.json"))

    if not args.skip_drift_check:
        _run_drift_check()

    status = _read_drift_status(status_path)
    if status is None:
        status = _get_latest_drift_from_db()
    if status is None:
        logger.info("No drift status available yet; skipping retrain.")
        return 0

    severity = status.get("severity") or "none"
    max_psi = status.get("max_psi")
    logger.info(
        "Drift status severity=%s max_psi=%s requests=%s window=[%s→%s]",
        severity,
        max_psi,
        status.get("request_count"),
        status.get("window_start"),
        status.get("window_end"),
    )

    if severity != "significant":
        logger.info("No significant drift detected; skipping retrain.")
        return 0

    min_labeled = int(cohort_cfg.get("min_labeled_cohort_size", 500))
    cohort_csv = Path(cohort_cfg.get("drifted_cohort_csv", "data/drifted_cohort_labeled.csv"))
    labeled_size = _count_csv_rows(cohort_csv)
    logger.info("Drifted cohort %s contains %d labeled rows (target %d)", cohort_csv, labeled_size, min_labeled)

    if labeled_size < min_labeled:
        logger.info(
            "Drift detected but insufficient labeled outcomes: %d < %d; deferring retrain.",
            labeled_size,
            min_labeled,
        )
        return 0

    env_extra = {
        "DRIFT_MAX_PSI": max_psi,
        "DRIFT_SEVERITY": severity,
        "COHORT_ID": status.get("cohort_id", ""),
        "DRIFTED_COHORT_CSV": cohort_csv,
        "COHORT_SAMPLE_WEIGHT": cohort_cfg.get("cohort_weight", 1.0),
        "COHORT_SIZE": labeled_size,
    }

    try:
        _run_retrain(env_extra)
    except subprocess.CalledProcessError as exc:
        logger.exception("Retraining job failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
