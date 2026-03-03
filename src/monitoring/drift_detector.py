"""
PSI-based drift detection with sliding window. Uses same preprocessing as baseline.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.features.preprocessing import ALL_FEATURE_COLS, fill_missing_baseline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _psi_bins(reference: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Edges for binning numeric or already-encoded categorical."""
    if np.issubdtype(reference.dtype, np.number):
        percentiles = np.linspace(0, 100, n_bins + 1)[1:-1]
        edges = np.percentile(reference, percentiles)
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([np.min(reference), np.max(reference)])
        return edges
    return np.unique(reference)


def _bin_counts(values: np.ndarray, edges: np.ndarray, numeric: bool) -> np.ndarray:
    if numeric and len(edges) >= 2:
        counts, _ = np.histogram(values, bins=np.concatenate([[-np.inf], edges[1:], [np.inf]]))
    else:
        counts = np.array([np.sum(values == e) for e in edges])
    counts = counts.astype(float) + 1e-6
    return counts / counts.sum()


def psi_single(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """PSI for a single feature (numeric or categorical)."""
    ref_flat = np.asarray(reference).flatten()
    cur_flat = np.asarray(current).flatten()
    # Use pandas NA check to support object/string dtypes
    ref_flat = ref_flat[~pd.isna(ref_flat)]
    cur_flat = cur_flat[~pd.isna(cur_flat)]
    if len(ref_flat) == 0 or len(cur_flat) == 0:
        return 0.0
    numeric = np.issubdtype(ref_flat.dtype, np.number) and np.issubdtype(cur_flat.dtype, np.number)
    if numeric:
        edges = _psi_bins(ref_flat, n_bins)
    else:
        ref_flat = ref_flat.astype(str)
        cur_flat = cur_flat.astype(str)
        edges = np.unique(ref_flat)
    if len(edges) == 0:
        return 0.0
    p_ref = _bin_counts(ref_flat, edges, numeric)
    p_cur = _bin_counts(cur_flat, edges, numeric)
    # Align lengths
    n = min(len(p_ref), len(p_cur))
    p_ref, p_cur = p_ref[:n], p_cur[:n]
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def compute_psi(
    df_baseline: pd.DataFrame,
    df_current: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Compute PSI per feature. Both DataFrames should have same columns (raw features).
    Uses baseline preprocessing for consistency; for numeric we use raw then bin.
    """
    cols = feature_columns or ALL_FEATURE_COLS
    df_baseline = fill_missing_baseline(df_baseline[cols].copy())
    df_current = fill_missing_baseline(df_current[cols].copy())
    psi_per_feature = {}
    for c in cols:
        if c not in df_baseline.columns or c not in df_current.columns:
            continue
        psi_per_feature[c] = psi_single(
            df_baseline[c].values,
            df_current[c].values,
            n_bins=n_bins,
        )
    return psi_per_feature


def run_drift_detection(
    baseline_csv_path: str | Path,
    current_df: pd.DataFrame,
    preprocessors_dir: Optional[str | Path] = None,
    window_size: Optional[int] = None,
    critical_features: Optional[List[str]] = None,
    psi_threshold: float = 0.2,
) -> Dict[str, Any]:
    """
    Compare current window to baseline; return PSI per feature, max PSI, severity.
    current_df: most recent W samples (e.g. from SQLite or live_unlabeled).
    """
    baseline_path = Path(baseline_csv_path)
    if not baseline_path.is_absolute():
        baseline_path = Path(__file__).resolve().parents[2] / baseline_path
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline CSV not found: {baseline_path}")
    df_baseline = pd.read_csv(baseline_path)
    df_baseline = df_baseline[ALL_FEATURE_COLS].copy()
    df_baseline = fill_missing_baseline(df_baseline)
    current_df = current_df[ALL_FEATURE_COLS].copy()
    current_df = fill_missing_baseline(current_df)

    psi_per_feature = compute_psi(df_baseline, current_df)
    max_psi = max(psi_per_feature.values()) if psi_per_feature else 0.0
    critical = critical_features or []
    max_critical_psi = max((psi_per_feature.get(f, 0) for f in critical), default=max_psi)

    if max_psi < psi_threshold:
        severity = "no_drift"
    elif max_psi < 0.25:
        severity = "moderate_drift"
    else:
        severity = "significant_drift"

    return {
        "psi_per_feature": psi_per_feature,
        "max_psi": max_psi,
        "max_critical_psi": max_critical_psi,
        "severity": severity,
        "window_size": len(current_df),
        "n_baseline": len(df_baseline),
    }
