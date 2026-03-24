#!/usr/bin/env python3
"""Entrypoint: drift detection (batch + sliding window) with cohort tagging."""
import sys
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml
from src.monitoring.cohorts import compute_cohort_id, mark_drifted_requests
from src.monitoring.drift_detector import run_drift_detection
from src.utils.logger import get_logger
from db.session import SessionLocal, init_db
from db.models import DriftMetric, Request

logger = get_logger(__name__)


def load_config() -> dict:
    config_path = ROOT / "configs" / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def _write_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _normalize_severity(raw_severity: str | None) -> str:
    mapping = {
        "no_drift": "none",
        "moderate_drift": "moderate",
        "significant_drift": "significant",
    }
    return mapping.get(raw_severity, raw_severity or "none")


def main() -> int:
    config = load_config()
    drift_cfg = config.get("drift", {})
    paths_cfg = config.get("paths", {})
    cohort_cfg = config.get("cohort", {})
    pipeline_cfg = config.get("pipeline", {})
    window_size = drift_cfg.get("window_size", 500)
    min_samples = drift_cfg.get("min_samples_before_drift", 100)
    baseline_csv = paths_cfg.get("train_csv", "data/train.csv")
    baseline_path = ROOT / baseline_csv
    summary_path = ROOT / pipeline_cfg.get("drift_status_path", "outputs/drift_status.json")

    if not baseline_path.exists():
        logger.warning("Baseline CSV not found: %s. Using live_unlabeled or skipping.", baseline_path)
        loan_path = ROOT / paths_cfg.get("loan_csv", "dataset/Loan.csv")
        if loan_path.exists():
            baseline_path = loan_path
        else:
            logger.error("No baseline data available.")
            return 1

    init_db()
    db = SessionLocal()
    try:
        request_count = db.query(Request).count()
        if request_count < min_samples:
            logger.info("Request count %d < %d; skipping drift (need more data).", request_count, min_samples)
            _write_summary(
                summary_path,
                {
                    "request_count": request_count,
                    "max_psi": None,
                    "severity": "insufficient_data",
                    "window_size": window_size,
                    "updated_at": datetime.utcnow().isoformat(),
                },
            )
            return 0

        import json as _json

        rows = db.query(Request).order_by(Request.id.desc()).limit(window_size).all()
        if not rows:
            return 0
        records = []
        for r in reversed(rows):
            if r.payload:
                records.append(_json.loads(r.payload))
        if not records:
            return 0
        df_current = pd.DataFrame(records)
        from src.features.preprocessing import ALL_FEATURE_COLS

        for c in ALL_FEATURE_COLS:
            if c not in df_current.columns:
                df_current[c] = None
        df_current = df_current[ALL_FEATURE_COLS]

        result = run_drift_detection(
            baseline_path,
            df_current,
            preprocessors_dir=ROOT / paths_cfg.get("preprocessors_dir", "."),
            window_size=window_size,
            critical_features=drift_cfg.get("critical_features"),
            psi_threshold=drift_cfg.get("psi_threshold", 0.2),
        )
        logger.info("Drift result: max_psi=%.4f severity=%s", result["max_psi"], result["severity"])

        window_start = min((r.created_at for r in rows if r.created_at), default=None)
        window_end = max((r.created_at for r in rows if r.created_at), default=None)
        severity_label = _normalize_severity(result.get("severity"))
        cohort_id = None
        if severity_label == "significant":
            prefix = cohort_cfg.get("id_prefix", "drift")
            cohort_id = compute_cohort_id(window_end, prefix=prefix)
            updated = mark_drifted_requests(db, cohort_id, window_start, window_end)
            logger.info("Marked %d requests as cohort %s", updated, cohort_id)

        summary_payload = {
            "request_count": request_count,
            "max_psi": result.get("max_psi"),
            "severity": severity_label,
            "severity_raw": result.get("severity"),
            "window_size": result.get("window_size"),
            "window_start": window_start.isoformat() if window_start else None,
            "window_end": window_end.isoformat() if window_end else None,
            "cohort_id": cohort_id,
            "updated_at": datetime.utcnow().isoformat(),
        }
        _write_summary(summary_path, summary_payload)

        window_index = db.query(DriftMetric).count()
        dm = DriftMetric(
            window_index=window_index + 1,
            max_psi=result.get("max_psi"),
            severity=severity_label,
            window_size=result.get("window_size"),
            request_count=request_count,
            window_start=window_start,
            window_end=window_end,
            cohort_id=cohort_id,
        )
        db.add(dm)
        db.commit()
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
