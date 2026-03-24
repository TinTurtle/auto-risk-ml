"""
LightGBM training with MLflow logging. Uses shared preprocessing from src/features/preprocessing.
"""
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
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


def _resolve_project_path(path: Optional[str | Path]) -> Optional[Path]:
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(__file__).resolve().parents[2] / candidate


def _assemble_training_dataframe(
    train_path: Path,
    drift_cohort_path: Optional[str | Path] = None,
    cohort_weight: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray, int]:
    df_train = pd.read_csv(train_path)
    df_train = df_train[ALL_FEATURE_COLS + [TARGET_COL]].copy()
    df_train = fill_missing_baseline(df_train)
    sample_weights = np.ones(len(df_train), dtype=float)
    cohort_size = 0
    cohort_path = _resolve_project_path(drift_cohort_path) if drift_cohort_path else None
    if cohort_path and cohort_path.exists():
        df_cohort = pd.read_csv(cohort_path)
        required_cols = ALL_FEATURE_COLS + [TARGET_COL]
        missing = [c for c in required_cols if c not in df_cohort.columns]
        if missing:
            logger.warning("Drifted cohort CSV missing columns: %s", missing)
        df_cohort = df_cohort.reindex(columns=required_cols)
        df_cohort = fill_missing_baseline(df_cohort)
        cohort_size = len(df_cohort)
        if cohort_size > 0:
            weights = np.full(cohort_size, cohort_weight or 1.0, dtype=float)
            df_train = pd.concat([df_train, df_cohort], ignore_index=True)
            sample_weights = np.concatenate([sample_weights, weights])
    elif drift_cohort_path:
        logger.info("Drifted cohort CSV not found: %s", drift_cohort_path)
    return df_train, sample_weights, cohort_size


def run_training(
    train_path: str | Path,
    otv_path: Optional[str | Path] = None,
    preprocessors_dir: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    refit_preprocessors: bool = False,
    lgb_params: Optional[Dict[str, Any]] = None,
    log_mlflow: bool = True,
    drift_cohort_path: Optional[str | Path] = None,
    cohort_weight: float = 1.0,
    mlflow_tags: Optional[Dict[str, str]] = None,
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

    df_train, sample_weights, cohort_size = _assemble_training_dataframe(
        train_path,
        drift_cohort_path,
        cohort_weight,
    )
    if refit_preprocessors:
        from src.features.preprocessing import fit_preprocessors

        fit_preprocessors(df_train, save_dir=preprocessors_dir)
        preprocessors_dir = preprocessors_dir or Path(__file__).resolve().parents[2]

    lgb_params_final = lgb_params or model_cfg.get("lgb")
    model, X_val, y_val = train_baseline_from_df(
        df_train,
        preprocessors_dir=preprocessors_dir,
        lgb_params=lgb_params_final,
        sample_weight=sample_weights,
    )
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

    mlflow_run_id = None
    mlflow_model_uri = None
    if log_mlflow:
        try:
            import mlflow
            from mlflow.models import infer_signature

            if mlflow_cfg.get("tracking_uri"):
                mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
            exp_name = mlflow_cfg.get("experiment_name", "credit_risk")
            mlflow.set_experiment(exp_name)
            with mlflow.start_run() as run:
                run_id = run.info.run_id
                params = get_baseline_params() if lgb_params is None else dict(lgb_params)
                params.update(
                    {
                        "cohort_weight": cohort_weight,
                        "cohort_size": cohort_size,
                        "train_rows": len(df_train),
                    }
                )
                if drift_cohort_path:
                    params["drift_cohort_path"] = str(drift_cohort_path)
                mlflow.log_params({k: str(v) for k, v in params.items() if v is not None})
                if mlflow_tags:
                    mlflow.set_tags(mlflow_tags)
                mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
                if otv_metrics:
                    mlflow.log_metrics({f"otv_{k}": v for k, v in otv_metrics.items()})
                sig = infer_signature(X_val, model.predict(X_val))
                mlflow.sklearn.log_model(model, "model", signature=sig)
                mlflow.log_artifact(str(ckpt_path))
                mlflow_run_id = run_id
                mlflow_model_uri = f"runs:/{run_id}/model"
        except Exception as e:
            logger.warning("MLflow logging failed: %s", e)

    return {
        "model": model,
        "val_metrics": val_metrics,
        "otv_metrics": otv_metrics,
        "checkpoint_path": str(ckpt_path),
        "mlflow_run_id": mlflow_run_id,
        "mlflow_model_uri": mlflow_model_uri,
        "cohort_size": cohort_size,
    }
