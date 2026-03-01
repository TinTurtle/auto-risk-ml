"""
Baseline LightGBM training — functionally equivalent to notebooks/test.ipynb.
Same split, same hyperparameters, same preprocessing. Uses shared preprocessors (existing pickles).
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.preprocessing import (
    ALL_FEATURE_COLS,
    TARGET_COL,
    fill_missing_baseline,
    transform_features,
)

# Must match test.ipynb
RANDOM_STATE = 42
TEST_SIZE = 0.2

BASELINE_LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}


def get_baseline_params() -> Dict[str, Any]:
    """Return copy of baseline LightGBM params (match test.ipynb)."""
    return dict(BASELINE_LGB_PARAMS)


def train_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessors_dir: Optional[str | Path] = None,
    val_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    early_stopping_rounds: int = 50,
    lgb_params: Optional[Dict[str, Any]] = None,
) -> Tuple[lgb.LGBMRegressor, np.ndarray, np.ndarray]:
    """
    Train baseline LightGBM. Returns (model, X_val_processed, y_val) for evaluation.
    Uses existing encoders/scaler from preprocessors_dir; does not fit preprocessors.
    """
    from sklearn.model_selection import train_test_split

    params = lgb_params or get_baseline_params()
    df = fill_missing_baseline(X[ALL_FEATURE_COLS].copy())
    X_processed = transform_features(df, preprocessors_dir=preprocessors_dir, fill_missing=False)

    X_train, X_val, y_train, y_val = train_test_split(
        X_processed, y, test_size=val_size, random_state=random_state
    )
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    return model, X_val, y_val


def train_baseline_from_df(
    df: pd.DataFrame,
    preprocessors_dir: Optional[str | Path] = None,
    **kwargs: Any,
) -> Tuple[lgb.LGBMRegressor, np.ndarray, np.ndarray]:
    """Convenience: train from full DataFrame with target column."""
    X = df[ALL_FEATURE_COLS]
    y = df[TARGET_COL]
    return train_baseline(X, y, preprocessors_dir=preprocessors_dir, **kwargs)
