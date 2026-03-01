#!/usr/bin/env python3
"""Split dataset/Loan.csv into data/train.csv and data/otv.csv (time or random split)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

def main():
    loan_path = ROOT / "dataset" / "Loan.csv"
    if not loan_path.exists():
        print("dataset/Loan.csv not found")
        return 1
    df = pd.read_csv(loan_path)
    # 80% train, 20% OTV (random split with seed to match baseline)
    train = df.sample(frac=0.8, random_state=42)
    otv = df.drop(train.index)
    out_dir = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    otv.to_csv(out_dir / "otv.csv", index=False)
    print(f"Wrote {len(train)} train, {len(otv)} OTV to data/")
    return 0

if __name__ == "__main__":
    sys.exit(main())
