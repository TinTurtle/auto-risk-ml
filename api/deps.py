"""Dependencies: DB session, model loader, config."""
from pathlib import Path
from typing import Any, Generator, Optional

import pandas as pd

from src.utils.logger import get_logger

# Project root
ROOT = Path(__file__).resolve().parents[1]
logger = get_logger(__name__)


def get_config() -> dict:
    import yaml
    config_path = ROOT / "configs" / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def get_preprocessors_dir() -> Path:
    cfg = get_config()
    p = cfg.get("paths", {}).get("preprocessors_dir", ".")
    return (ROOT / p).resolve() if not Path(p).is_absolute() else Path(p)


def load_production_model():
    """Load current production LightGBM model, preferring MLflow registry if configured."""
    import pickle

    cfg = get_config()
    mlflow_cfg = cfg.get("mlflow", {})
    registry_name = mlflow_cfg.get("model_registry_name")
    if registry_name:
        try:
            import mlflow

            from mlflow.sklearn import load_model as mlflow_load_model

            if mlflow_cfg.get("tracking_uri"):
                mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
            stage = mlflow_cfg.get("production_stage", "Production")
            model_uri = f"models:/{registry_name}/{stage}"
            return mlflow_load_model(model_uri)
        except Exception as exc:
            logger.warning("MLflow registry load failed: %s", exc)

    model_cfg = cfg.get("model", {})
    ckpt = model_cfg.get("production_checkpoint", "outputs/checkpoints/lightgbm_v0.pkl")
    path = ROOT / ckpt if not Path(ckpt).is_absolute() else Path(ckpt)
    if not path.exists():
        raise FileNotFoundError(f"Production model not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def get_db():
    from db.session import SessionLocal
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_model_and_preprocessors():
    """Lazy load model once per request/startup; preprocessors dir from config."""
    model = load_production_model()
    preprocessors_dir = get_preprocessors_dir()
    return model, preprocessors_dir
