#!/usr/bin/env python3
"""
Build a labeled training dataset by joining request payloads with outcome labels.
Writes to data/train_augmented.csv by default.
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

DEFAULT_OUTPUT = "data/train_augmented.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="Output CSV path")
    ap.add_argument("--base-train", default="data/train.csv", help="Existing baseline train CSV")
    ap.add_argument("--recent-weight", type=float, default=0.3, help="Fraction of recent data in mix")
    ap.add_argument("--base-weight", type=float, default=0.7, help="Fraction of baseline data in mix")
    ap.add_argument("--max-recent", type=int, default=5000, help="Max recent labeled rows to use")
    args = ap.parse_args()

    init_db()
    db = SessionLocal()
    try:
        rows = (
            db.query(Request, RequestOutcome)
            .join(RequestOutcome, RequestOutcome.request_id == Request.id)
            .order_by(Request.id.asc())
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

        df_new = pd.DataFrame(records)
        if len(df_new) > args.max_recent:
            df_new = df_new.sample(n=args.max_recent, random_state=42)

        base_path = ROOT / args.base_train
        if base_path.exists():
            df_base = pd.read_csv(base_path)
            cols = ALL_FEATURE_COLS + [TARGET_COL]
            df_base = df_base[cols].copy()
        else:
            df_base = pd.DataFrame(columns=ALL_FEATURE_COLS + [TARGET_COL])

        # Weighted mix: sample with replacement to keep ratio stable
        if len(df_base) == 0:
            df_all = df_new
        else:
            w_recent = max(args.recent_weight, 0.0)
            w_base = max(args.base_weight, 0.0)
            total = w_recent + w_base
            if total == 0:
                w_recent, w_base, total = 0.3, 0.7, 1.0
            w_recent /= total
            w_base /= total
            n_total = len(df_base)
            n_recent = max(1, int(n_total * w_recent))
            n_base = max(1, int(n_total * w_base))
            df_recent = df_new.sample(n=min(n_recent, len(df_new)), replace=len(df_new) < n_recent, random_state=42)
            df_base_sample = df_base.sample(n=n_base, replace=len(df_base) < n_base, random_state=42)
            df_all = pd.concat([df_base_sample, df_recent], ignore_index=True)

        out_path = ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(out_path, index=False)
        logger.info("Wrote augmented training data: %s (rows=%d)", out_path, len(df_all))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
