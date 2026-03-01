#!/usr/bin/env python3
"""Demo: simulate drift for testing. Writes modified data to data/live_unlabeled.csv or injects into DB."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import pandas as pd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/train.csv", help="Baseline CSV")
    ap.add_argument("--output", default="data/live_unlabeled.csv", help="Output with drift")
    ap.add_argument("--shift-mean", type=float, default=0.0, help="Add to numeric columns (e.g. 0.5)")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply numeric columns")
    ap.add_argument("--n-rows", type=int, default=200, help="Number of rows to sample")
    args = ap.parse_args()

    input_path = ROOT / args.input
    if not input_path.exists():
        input_path = ROOT / "dataset/Loan.csv"
    if not input_path.exists():
        print("No input CSV found.")
        return 1

    df = pd.read_csv(input_path)
    df = df.sample(n=min(args.n_rows, len(df)), random_state=42).copy()

    from src.features.preprocessing import NUMERIC_FEATURES
    for c in NUMERIC_FEATURES:
        if c in df.columns:
            df[c] = df[c] * args.scale + args.shift_mean

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out} with synthetic drift (shift_mean={args.shift_mean}, scale={args.scale}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
