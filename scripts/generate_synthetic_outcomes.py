#!/usr/bin/env python3
"""
Generate synthetic labeled outcomes for recent requests (demo only).
Writes data/recent_outcomes.csv with columns: request_id, RiskScore
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.session import SessionLocal, init_db
from db.models import Request
from src.features.preprocessing import ALL_FEATURE_COLS, fill_missing_baseline, transform_features
from api.deps import load_production_model, get_preprocessors_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT = "data/recent_outcomes.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="Number of outcomes to generate")
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="CSV output path")
    ap.add_argument("--noise-std", type=float, default=0.1, help="Gaussian noise std added to predictions")
    args = ap.parse_args()

    init_db()
    db = SessionLocal()
    try:
        rows = db.query(Request).order_by(Request.id.desc()).limit(args.n).all()
        if not rows:
            logger.error("No requests found to label.")
            return 1

        records = []
        for r in reversed(rows):
            if not r.payload:
                continue
            try:
                payload = json.loads(r.payload)
            except Exception:
                continue
            record = {k: payload.get(k) for k in ALL_FEATURE_COLS}
            record["request_id"] = r.id
            records.append(record)

        if not records:
            logger.error("No valid request payloads found.")
            return 1

        df = pd.DataFrame(records)
        request_ids = df.pop("request_id")
        df = df[ALL_FEATURE_COLS].copy()
        df = fill_missing_baseline(df)

        model = load_production_model()
        X = transform_features(df, preprocessors_dir=get_preprocessors_dir(), fill_missing=False)
        preds = model.predict(X)
        if args.noise_std > 0:
            preds = preds + np.random.normal(0, args.noise_std, size=len(preds))

        out_df = pd.DataFrame({"request_id": request_ids.values, "RiskScore": preds})
        out_path = ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        logger.info("Wrote synthetic outcomes: %s (rows=%d)", out_path, len(out_df))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
