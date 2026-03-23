#!/usr/bin/env python3
"""
Ingest labeled outcomes for past requests into SQLite.
Expected CSV columns: request_id, RiskScore
"""
import argparse
from pathlib import Path

import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.session import SessionLocal, init_db
from db.models import RequestOutcome
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_INPUT = "data/recent_outcomes.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT, help="CSV with request_id and RiskScore")
    args = ap.parse_args()

    path = ROOT / args.input
    if not path.exists():
        logger.error("Input CSV not found: %s", path)
        return 1

    df = pd.read_csv(path)
    if "request_id" not in df.columns or "RiskScore" not in df.columns:
        logger.error("CSV must include request_id and RiskScore columns.")
        return 1

    init_db()
    db = SessionLocal()
    try:
        existing = {
            rid for (rid,) in db.query(RequestOutcome.request_id).all()
        }
        inserted = 0
        for _, row in df.iterrows():
            rid = int(row["request_id"])
            if rid in existing:
                continue
            score = float(row["RiskScore"])
            db.add(RequestOutcome(request_id=rid, risk_score=score))
            inserted += 1
        db.commit()
        logger.info("Inserted %d new outcomes (skipped %d existing).", inserted, len(df) - inserted)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
