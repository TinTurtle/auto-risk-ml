"""Tests for baseline preprocessing (must match notebooks/test.ipynb)."""
import numpy as np
import pandas as pd
import pytest

from src.features.preprocessing import (
    ALL_FEATURE_COLS,
    TARGET_COL,
    NUMERIC_FEATURES,
    ONE_HOT_CATEGORICAL_FEATURES,
    ORDINAL_CATEGORICAL_FEATURES,
    fill_missing_baseline,
)


def test_feature_lists():
    assert TARGET_COL == "RiskScore"
    assert len(ALL_FEATURE_COLS) == 33
    assert set(ALL_FEATURE_COLS) == set(NUMERIC_FEATURES + ONE_HOT_CATEGORICAL_FEATURES + ORDINAL_CATEGORICAL_FEATURES)


def test_fill_missing_baseline():
    df = pd.DataFrame({c: [1.0, 2.0, np.nan] for c in NUMERIC_FEATURES})
    for c in ONE_HOT_CATEGORICAL_FEATURES + ORDINAL_CATEGORICAL_FEATURES:
        df[c] = ["a", "b", np.nan]
    out = fill_missing_baseline(df)
    assert out[NUMERIC_FEATURES[0]].isna().sum() == 0
    assert out[ONE_HOT_CATEGORICAL_FEATURES[0]].isna().sum() == 0
