#!/usr/bin/env python3
"""
Send a batch of prediction requests to the API to simulate online traffic.
Reads data/live_unlabeled.csv, samples N rows, and POSTs payloads to /predict.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import requests

# Ensure project root on path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.preprocessing import (
    ALL_FEATURE_COLS,
    ONE_HOT_CATEGORICAL_FEATURES,
    ORDINAL_CATEGORICAL_FEATURES,
    fill_missing_baseline,
)

DEFAULT_API_URL = "http://localhost:8000/predict"
DEFAULT_N_REQUESTS = 120
DEFAULT_INPUT_CSV = "data/live_unlabeled.csv"


def _to_builtin(value: Any) -> Any:
    """Convert numpy/pandas scalars to Python builtins for JSON serialization."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def build_payload(row: pd.Series) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for col in ALL_FEATURE_COLS:
        val = row[col]
        payload[col] = _to_builtin(val)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Fill request window by calling /predict repeatedly.")
    ap.add_argument("--api-url", default=DEFAULT_API_URL, help="Predict endpoint URL")
    ap.add_argument("--n-requests", type=int, default=DEFAULT_N_REQUESTS, help="Number of requests to send")
    ap.add_argument("--input-csv", default=DEFAULT_INPUT_CSV, help="CSV to sample rows from")
    args = ap.parse_args()

    input_path = ROOT / args.input_csv
    if not input_path.exists():
        print(f"Input CSV not found: {input_path}")
        return 1

    df = pd.read_csv(input_path)
    missing = [c for c in ALL_FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"Input CSV missing required columns: {missing}")
        return 1
    # Keep only feature columns and fill missing values to satisfy API schema
    df = df[ALL_FEATURE_COLS].copy()
    df = fill_missing_baseline(df)
    # API expects categorical fields as strings (Pydantic schema). Cast explicitly.
    cat_cols = ONE_HOT_CATEGORICAL_FEATURES + ORDINAL_CATEGORICAL_FEATURES
    for c in cat_cols:
        df[c] = df[c].astype(str)

    n = min(args.n_requests, len(df))
    if n <= 0:
        print("No rows to sample; exiting.")
        return 0

    sample = df.sample(n=n, random_state=42)

    print(f"Sending {n} requests to {args.api_url}...")
    ok = 0
    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        payload = build_payload(row)
        try:
            resp = requests.post(args.api_url, json=payload, timeout=10)
        except Exception as e:
            print(f"[{i}/{n}] Request failed: {e}")
            continue

        if resp.status_code >= 400:
            body = resp.text
            try:
                body = json.dumps(resp.json())
            except Exception:
                pass
            print(f"[{i}/{n}] Failed: status={resp.status_code} body={body}")
            continue

        ok += 1
        if i % 10 == 0 or i == n:
            print(f"Progress: {i}/{n} (ok={ok})")

    print(f"Done. Success={ok}, Failed={n - ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
