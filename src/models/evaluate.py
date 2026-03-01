"""Model evaluation (RMSE, MAE, R²) and OTV comparison."""
from typing import Any, Dict

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """Return dict with rmse, mae, r2."""
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def compare_models_otv(
    model_current: Any,
    model_new: Any,
    X_otv: np.ndarray,
    y_otv: np.ndarray,
    improvement_margin: float = 0.0,
    metric: str = "rmse",
) -> bool:
    """
    Return True if model_new is better than model_current on OTV by at least improvement_margin.
    For RMSE/MAE, better means lower; for R2, better means higher (margin applied as improvement).
    """
    m_cur = evaluate_model(model_current, X_otv, y_otv)
    m_new = evaluate_model(model_new, X_otv, y_otv)
    if metric == "r2":
        return m_new["r2"] >= m_cur["r2"] + improvement_margin
    # rmse, mae: lower is better
    return m_new[metric] <= m_cur[metric] - improvement_margin
