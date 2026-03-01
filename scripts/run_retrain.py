#!/usr/bin/env python3
"""Entrypoint: retrain model using baseline preprocessing. Optionally refit encoders."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pickle
import yaml
from src.models.train import run_training
from src.models.evaluate import compare_models_otv, evaluate_model
from src.features.preprocessing import transform_features, fill_missing_baseline, ALL_FEATURE_COLS, TARGET_COL
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config():
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    paths = config.get("paths", {})
    model_cfg = config.get("model", {})
    refit = config.get("model", {}).get("refit_preprocessors", False)
    improvement_margin = model_cfg.get("improvement_margin", 0.0)
    otv_path = ROOT / paths.get("otv_csv", "data/otv.csv")
    prod_ckpt = ROOT / model_cfg.get("production_checkpoint", "outputs/checkpoints/lightgbm_v0.pkl")
    checkpoint_dir = ROOT / model_cfg.get("checkpoint_dir", "outputs/checkpoints")

    result = run_training(
        train_path=ROOT / paths.get("train_csv", "data/train.csv"),
        otv_path=otv_path if otv_path.exists() else None,
        preprocessors_dir=ROOT / paths.get("preprocessors_dir", "."),
        checkpoint_dir=checkpoint_dir,
        refit_preprocessors=refit,
        lgb_params=model_cfg.get("lgb"),
        log_mlflow=True,
    )

    if not result.get("otv_metrics") or not prod_ckpt.exists():
        logger.info("No OTV or no current production checkpoint; skipping promote.")
        return 0

    with open(prod_ckpt, "rb") as f:
        model_current = pickle.load(f)
    model_new = result["model"]
    import pandas as pd
    df_otv = pd.read_csv(otv_path)
    df_otv = df_otv[ALL_FEATURE_COLS + [TARGET_COL]].copy()
    df_otv = fill_missing_baseline(df_otv)
    X_otv = transform_features(df_otv, preprocessors_dir=ROOT / paths.get("preprocessors_dir", "."), fill_missing=False)
    y_otv = df_otv[TARGET_COL]

    if compare_models_otv(model_current, model_new, X_otv, y_otv, improvement_margin=improvement_margin, metric="rmse"):
        with open(prod_ckpt, "wb") as f:
            pickle.dump(model_new, f)
        logger.info("Promoted new model to production (%s).", prod_ckpt)
    else:
        logger.info("New model did not improve by margin; keeping current production.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
