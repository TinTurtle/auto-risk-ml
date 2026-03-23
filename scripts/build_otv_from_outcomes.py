#!/usr/bin/env python3
"""
Build an OTV dataset from the most recent labeled outcomes.
Writes to data/otv_recent.csv by default.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.session import SessionLocal, init_db
from db.models import Request, RequestOutcome
from src.features.preprocessing import ALL_FEATURE_COLS, TARGET_COL
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT = "data/otv_recent.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="Output CSV path")
    ap.add_argument("--max-rows", type=int, default=500, help="Max recent rows to include")
    args = ap.parse_args()

    init_db()
    db = SessionLocal()
    try:
        rows = (
            db.query(Request, RequestOutcome)
            .join(RequestOutcome, RequestOutcome.request_id == Request.id)
            .order_by(RequestOutcome.created_at.desc())
            .limit(args.max_rows)
            .all()
        )
        if not rows:
            logger.warning("No labeled outcomes found; nothing to build.")
            return 0

        records = []
        for req, out in rows:
            if not req.payload:
                continue
            try:
                payload = json.loads(req.payload)
            except Exception:
                continue
            record = {k: payload.get(k) for k in ALL_FEATURE_COLS}
            record[TARGET_COL] = out.risk_score
            records.append(record)

        if not records:
            logger.warning("No valid labeled records found; nothing to build.")
            return 0

        df = pd.DataFrame(records)
        out_path = ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info("Wrote recent OTV data: %s (rows=%d)", out_path, len(df))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
