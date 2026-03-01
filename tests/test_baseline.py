"""Tests for baseline model (params and train interface)."""
from src.models.baseline import get_baseline_params


def test_baseline_params():
    p = get_baseline_params()
    assert p["objective"] == "regression"
    assert p["metric"] == "rmse"
    assert "n_estimators" in p
    assert "learning_rate" in p
    assert "num_leaves" in p
