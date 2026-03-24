#!/usr/bin/env python3
"""Join drifted request payloads with labeled outcomes to build a retrainable cohort."""
import argparse
import json
from pathlib import Path

import pandas as pd

from db.session import SessionLocal, init_db
from db.models import Request
from src.features.preprocessing import ALL_FEATURE_COLS, TARGET_COL, fill_missing_baseline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract drifted cohort records with labels.")
    parser.add_argument("--output", default="data/drifted_cohort_labeled.csv", help="Path to emit labeled cohort CSV.")
    parser.add_argument("--labels", default="data/recent_outcomes.csv", help="CSV with request_id + RiskScore labels.")
    args = parser.parse_args()

    label_path = Path(args.labels)
    if not label_path.exists():
        logger.error("Labels file not found: %s", label_path)
        return 1

    init_db()
    db = SessionLocal()
    try:
        rows = (
            db.query(Request.id, Request.payload)
            .filter(Request.cohort_id.isnot(None))
            .order_by(Request.created_at)
            .all()
        )
    finally:
        db.close()

    if not rows:
        logger.info("No cohort-marked requests found.")
        return 0

    records = []
    for request_id, payload in rows:
        if not payload:
            continue
        try:
            rec = json.loads(payload)
        except json.JSONDecodeError:
            continue
        rec["request_id"] = request_id
        records.append(rec)

    if not records:
        logger.info("No valid payloads to export.")
        return 0

    df_features = pd.DataFrame(records)
    for col in ALL_FEATURE_COLS:
        if col not in df_features.columns:
            df_features[col] = None
    df_features = df_features[[*ALL_FEATURE_COLS, "request_id"]]

    df_labels = pd.read_csv(label_path)
    if TARGET_COL not in df_labels.columns or "request_id" not in df_labels.columns:
        logger.error("Label CSV must contain request_id and %s columns.", TARGET_COL)
        return 1

    df_combined = df_features.merge(df_labels, on="request_id", how="inner")
    if df_combined.empty:
        logger.info("No labeled rows for current cohort.")
        return 0

    df_output = df_combined.drop(columns=["request_id"]).copy()
    df_output = df_output[ALL_FEATURE_COLS + [TARGET_COL]]
    df_output = fill_missing_baseline(df_output)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_output.to_csv(out_path, index=False)
    logger.info("Extracted drifted cohort with %d rows to %s", len(df_output), out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
