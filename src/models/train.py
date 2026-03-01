"""
LightGBM training with MLflow logging. Uses shared preprocessing from src/features/preprocessing.
"""
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.features.preprocessing import (
    ALL_FEATURE_COLS,
    TARGET_COL,
    transform_features,
    fill_missing_baseline,
)
from src.models.baseline import get_baseline_params, train_baseline_from_df
from src.models.evaluate import evaluate_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_config() -> Dict[str, Any]:
    import yaml
    config_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def run_training(
    train_path: str | Path,
    otv_path: Optional[str | Path] = None,
    preprocessors_dir: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    refit_preprocessors: bool = False,
    lgb_params: Optional[Dict[str, Any]] = None,
    log_mlflow: bool = True,
) -> Any:
    """
    Load train (and optionally OTV) data, optionally refit preprocessors, train LightGBM,
    evaluate on validation and OTV, log to MLflow, save checkpoint.
    """
    import pickle

    config = _load_config()
    paths = config.get("paths", {})
    mlflow_cfg = config.get("mlflow", {})
    model_cfg = config.get("model", {})

    train_path = Path(train_path or paths.get("train_csv", "data/train.csv"))
    if not train_path.is_absolute():
        train_path = Path(__file__).resolve().parents[2] / train_path
    if not train_path.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_path}")

    df_train = pd.read_csv(train_path)
    df_train = df_train[ALL_FEATURE_COLS + [TARGET_COL]].copy()
    df_train = fill_missing_baseline(df_train)

    if refit_preprocessors:
        from src.features.preprocessing import fit_preprocessors
        fit_preprocessors(df_train, save_dir=preprocessors_dir)
        preprocessors_dir = preprocessors_dir or Path(__file__).resolve().parents[2]

    model, X_val, y_val = train_baseline_from_df(df_train, preprocessors_dir=preprocessors_dir, lgb_params=lgb_params or model_cfg.get("lgb"))
    val_metrics = evaluate_model(model, X_val, y_val)

    otv_metrics = None
    otv_path = Path(otv_path or paths.get("otv_csv", "data/otv.csv"))
    if not otv_path.is_absolute():
        otv_path = Path(__file__).resolve().parents[2] / otv_path
    if otv_path.exists():
        df_otv = pd.read_csv(otv_path)
        df_otv = df_otv[ALL_FEATURE_COLS + [TARGET_COL]].copy()
        df_otv = fill_missing_baseline(df_otv)
        X_otv = transform_features(df_otv, preprocessors_dir=preprocessors_dir, fill_missing=False)
        y_otv = df_otv[TARGET_COL]
        otv_metrics = evaluate_model(model, X_otv, y_otv)
        logger.info("OTV metrics: %s", otv_metrics)

    checkpoint_dir = Path(checkpoint_dir or model_cfg.get("checkpoint_dir", "outputs/checkpoints"))
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path(__file__).resolve().parents[2] / checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "lightgbm_v1.pkl"
    with open(ckpt_path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved model to %s", ckpt_path)

    if log_mlflow:
        try:
            import mlflow
            from mlflow.models import infer_signature
            exp_name = mlflow_cfg.get("experiment_name", "credit_risk")
            mlflow.set_experiment(exp_name)
            with mlflow.start_run():
                mlflow.log_params(get_baseline_params() if lgb_params is None else lgb_params)
                mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
                if otv_metrics:
                    mlflow.log_metrics({f"otv_{k}": v for k, v in otv_metrics.items()})
                sig = infer_signature(X_val, model.predict(X_val))
                mlflow.sklearn.log_model(model, "model", signature=sig)
                mlflow.log_artifact(str(ckpt_path))
                if mlflow_cfg.get("model_name"):
                    mlflow.register_model(f"runs:/{mlflow.get_run(mlflow.active_run().info.run_id).info.run_id}/model", mlflow_cfg["model_name"])
        except Exception as e:
            logger.warning("MLflow logging failed: %s", e)

    return {"model": model, "val_metrics": val_metrics, "otv_metrics": otv_metrics, "checkpoint_path": str(ckpt_path)}
