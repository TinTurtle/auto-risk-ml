#!/usr/bin/env python3
"""
Simulate ground-truth outcomes from request payloads (for research/demo).
Creates labels using a deterministic feature-driven function + noise.
Writes data/recent_outcomes.csv with columns: request_id, RiskScore.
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
from src.features.preprocessing import ALL_FEATURE_COLS, NUMERIC_FEATURES
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT = "data/recent_outcomes.csv"


def _hash_to_weight(s: str, mod: int = 7) -> float:
    return (abs(hash(s)) % mod) / (mod - 1)  # 0..1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="Number of outcomes to generate")
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="CSV output path")
    ap.add_argument("--noise-std", type=float, default=0.05, help="Gaussian noise std")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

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
            rec = {k: payload.get(k) for k in ALL_FEATURE_COLS}
            rec["request_id"] = r.id
            records.append(rec)

        if not records:
            logger.error("No valid request payloads found.")
            return 1

        df = pd.DataFrame(records)
        request_ids = df.pop("request_id")
        df = df[ALL_FEATURE_COLS].copy()

        # Numeric normalization within sample
        num = df[NUMERIC_FEATURES].astype(float)
        num = (num - num.mean()) / (num.std(ddof=0) + 1e-6)

        # Categorical signal via stable hashing
        cat_cols = [c for c in df.columns if c not in NUMERIC_FEATURES]
        cat_signal = np.zeros(len(df))
        for c in cat_cols:
            cat_signal += df[c].astype(str).map(_hash_to_weight).values
        cat_signal = (cat_signal - cat_signal.mean()) / (cat_signal.std(ddof=0) + 1e-6)

        # Ground-truth function (linear + interactions)
        w = rng.normal(0, 0.5, size=num.shape[1])
        linear = num.values @ w
        interaction = 0.3 * num["DebtToIncomeRatio"].values * num["CreditScore"].values
        score = 0.6 * linear + 0.2 * cat_signal + interaction
        score = 1 / (1 + np.exp(-score))  # sigmoid
        score = score + rng.normal(0, args.noise_std, size=len(score))
        score = np.clip(score, 0, 1)

        out_df = pd.DataFrame({"request_id": request_ids.values, "RiskScore": score})
        out_path = ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        logger.info("Wrote simulated outcomes: %s (rows=%d)", out_path, len(out_df))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
