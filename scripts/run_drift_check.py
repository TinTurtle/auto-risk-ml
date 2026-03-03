#!/usr/bin/env python3
"""
Entrypoint: drift detection (batch + sliding window). Uses same preprocessing as baseline.
After first 100 samples in DB, uses rolling window from SQLite; else uses CSV batch.
"""
import sys
import json
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml
from src.monitoring.drift_detector import run_drift_detection
from src.utils.logger import get_logger
from db.session import SessionLocal, init_db
from db.models import DriftMetric

logger = get_logger(__name__)


def load_config():
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)

def _write_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    config = load_config()
    drift_cfg = config.get("drift", {})
    paths_cfg = config.get("paths", {})
    window_size = drift_cfg.get("window_size", 500)
    min_samples = drift_cfg.get("min_samples_before_drift", 100)
    baseline_csv = paths_cfg.get("train_csv", "data/train.csv")
    baseline_path = ROOT / baseline_csv
    summary_path = ROOT / "outputs" / "sliding_window_drift.json"

    if not baseline_path.exists():
        logger.warning("Baseline CSV not found: %s. Using live_unlabeled or skipping.", baseline_path)
        # Optional: use Loan.csv as baseline if train.csv missing
        loan_path = ROOT / paths_cfg.get("loan_csv", "dataset/Loan.csv")
        if loan_path.exists():
            baseline_path = loan_path
        else:
            logger.error("No baseline data available.")
            return 1

    init_db()
    db = SessionLocal()
    try:
        from db.models import Request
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
                },
            )
            return 0

        # Build current window from recent requests (payload JSON -> DataFrame)
        import json
        rows = db.query(Request).order_by(Request.id.desc()).limit(window_size).all()
        if not rows:
            return 0
        records = []
        for r in reversed(rows):
            if r.payload:
                records.append(json.loads(r.payload))
        if not records:
            return 0
        df_current = pd.DataFrame(records)
        # Align columns to baseline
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
        _write_summary(
            summary_path,
            {
                "request_count": request_count,
                "max_psi": result["max_psi"],
                "severity": result["severity"],
                "window_size": result["window_size"],
            },
        )

        dm = DriftMetric(
            window_index=None,
            max_psi=result["max_psi"],
            severity=result["severity"],
            window_size=result["window_size"],
        )
        db.add(dm)
        db.commit()
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
