#!/usr/bin/env python3
"""Entrypoint: retrain model using baseline preprocessing. Optionally refit encoders."""
import sys
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pickle
import yaml
from src.models.train import run_training
from src.models.evaluate import compare_models_otv, evaluate_model
from src.features.preprocessing import transform_features, fill_missing_baseline, ALL_FEATURE_COLS, TARGET_COL
from src.utils.logger import get_logger
from db.session import SessionLocal, init_db
from db.models import RetrainRun

logger = get_logger(__name__)


def load_config():
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


def main():
    init_db()
    db = SessionLocal()
    try:
        config = load_config()
        paths = config.get("paths", {})
        model_cfg = config.get("model", {})
        refit = config.get("model", {}).get("refit_preprocessors", False)
        improvement_margin = model_cfg.get("improvement_margin", 0.0)
        otv_override = os.environ.get("OTV_CSV_OVERRIDE")
        otv_path = Path(otv_override) if otv_override else (ROOT / paths.get("otv_csv", "data/otv.csv"))
        prod_ckpt = ROOT / model_cfg.get("production_checkpoint", "outputs/checkpoints/lightgbm_v0.pkl")
        checkpoint_dir = ROOT / model_cfg.get("checkpoint_dir", "outputs/checkpoints")

        drift_max_psi = os.environ.get("DRIFT_MAX_PSI")
        drift_severity = os.environ.get("DRIFT_SEVERITY")
        drift_max_psi = float(drift_max_psi) if drift_max_psi is not None else None

        train_override = os.environ.get("TRAIN_CSV_OVERRIDE")
        train_path = train_override or str(ROOT / paths.get("train_csv", "data/train.csv"))
        result = run_training(
            train_path=train_path,
            otv_path=otv_path if otv_path.exists() else None,
            preprocessors_dir=ROOT / paths.get("preprocessors_dir", "."),
            checkpoint_dir=checkpoint_dir,
            refit_preprocessors=refit,
            lgb_params=model_cfg.get("lgb"),
            log_mlflow=True,
        )

        promoted = False
        status = "success"
        error = None
        metrics_payload = {
            "val_metrics": result.get("val_metrics"),
            "otv_metrics_new": result.get("otv_metrics"),
            "improvement_margin": improvement_margin,
            "comparison_metric": "rmse",
            "train_path": train_path,
        }

        if not result.get("otv_metrics") or not prod_ckpt.exists():
            logger.info("No OTV or no current production checkpoint; skipping promote.")
            status = "skipped"
        else:
            with open(prod_ckpt, "rb") as f:
                model_current = pickle.load(f)
            model_new = result["model"]
            import pandas as pd
            df_otv = pd.read_csv(otv_path)
            df_otv = df_otv[ALL_FEATURE_COLS + [TARGET_COL]].copy()
            df_otv = fill_missing_baseline(df_otv)
            X_otv = transform_features(
                df_otv,
                preprocessors_dir=ROOT / paths.get("preprocessors_dir", "."),
                fill_missing=False,
            )
            y_otv = df_otv[TARGET_COL]

            metrics_payload["otv_metrics_current"] = evaluate_model(model_current, X_otv, y_otv)
            if compare_models_otv(
                model_current,
                model_new,
                X_otv,
                y_otv,
                improvement_margin=improvement_margin,
                metric="rmse",
            ):
                with open(prod_ckpt, "wb") as f:
                    pickle.dump(model_new, f)
                promoted = True
                logger.info("Promoted new model to production (%s).", prod_ckpt)
            else:
                logger.info("New model did not improve by margin; keeping current production.")

        rr = RetrainRun(
            drift_max_psi=drift_max_psi,
            drift_severity=drift_severity,
            status=status,
            promoted=promoted,
            old_checkpoint=str(prod_ckpt),
            new_checkpoint=str(result.get("checkpoint_path")) if result else None,
            metrics_json=json.dumps(metrics_payload),
            error=error,
        )
        db.add(rr)
        db.commit()
        return 0
    except Exception as e:
        logger.exception("Retrain failed: %s", e)
        rr = RetrainRun(
            drift_max_psi=None,
            drift_severity=None,
            status="failed",
            promoted=False,
            old_checkpoint=None,
            new_checkpoint=None,
            metrics_json=None,
            error=str(e),
        )
        db.add(rr)
        db.commit()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
