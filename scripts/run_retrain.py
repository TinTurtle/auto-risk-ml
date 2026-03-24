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


def main() -> int:
    init_db()
    db = SessionLocal()
    try:
        config = load_config()
        paths = config.get("paths", {})
        model_cfg = config.get("model", {})
        cohort_cfg = config.get("cohort", {})
        mlflow_cfg = config.get("mlflow", {})
        refit = model_cfg.get("refit_preprocessors", False)
        improvement_margin = model_cfg.get("improvement_margin", 0.0)
        otv_override = os.environ.get("OTV_CSV_OVERRIDE")
        otv_path = Path(otv_override) if otv_override else (ROOT / paths.get("otv_csv", "data/otv.csv"))
        prod_ckpt = ROOT / model_cfg.get("production_checkpoint", "outputs/checkpoints/lightgbm_v0.pkl")
        checkpoint_dir = ROOT / model_cfg.get("checkpoint_dir", "outputs/checkpoints")

        drift_max_psi = os.environ.get("DRIFT_MAX_PSI")
        drift_severity = os.environ.get("DRIFT_SEVERITY")
        drift_max_psi_val = float(drift_max_psi) if drift_max_psi is not None else None

        train_override = os.environ.get("TRAIN_CSV_OVERRIDE")
        train_path = train_override or str(ROOT / paths.get("train_csv", "data/train.csv"))
        drifted_cohort_csv = os.environ.get("DRIFTED_COHORT_CSV") or cohort_cfg.get("drifted_cohort_csv", "data/drifted_cohort_labeled.csv")
        cohort_weight = float(os.environ.get("COHORT_SAMPLE_WEIGHT") or cohort_cfg.get("cohort_weight", 1.0))
        cohort_id = os.environ.get("COHORT_ID")
        mlflow_tags = {
            "run_type": "retrain_drifted_cohort" if cohort_id else "retrain_baseline",
            "cohort_id": cohort_id or "",
            "drift_severity": drift_severity or "unknown",
            "max_psi_at_trigger": str(drift_max_psi_val) if drift_max_psi_val is not None else "",
        }
        result = run_training(
            train_path=train_path,
            otv_path=otv_path if otv_path.exists() else None,
            preprocessors_dir=ROOT / paths.get("preprocessors_dir", "."),
            checkpoint_dir=checkpoint_dir,
            refit_preprocessors=refit,
            lgb_params=model_cfg.get("lgb"),
            log_mlflow=True,
            drift_cohort_path=drifted_cohort_csv,
            cohort_weight=cohort_weight,
            mlflow_tags=mlflow_tags,
        )

        promoted = False
        status = "success"
        error: str | None = None
        registered_model_version: str | None = None
        metrics_payload = {
            "val_metrics": result.get("val_metrics"),
            "otv_metrics_new": result.get("otv_metrics"),
            "improvement_margin": improvement_margin,
            "comparison_metric": "rmse",
            "train_path": train_path,
            "cohort_id": cohort_id,
            "cohort_size": result.get("cohort_size"),
            "cohort_weight": cohort_weight,
            "drift_max_psi": drift_max_psi_val,
            "drift_severity": drift_severity,
            "mlflow_run_id": result.get("mlflow_run_id"),
        }

        model_current = None
        if prod_ckpt.exists():
            with open(prod_ckpt, "rb") as f:
                model_current = pickle.load(f)
        elif mlflow_cfg.get("model_registry_name"):
            try:
                import mlflow

                from mlflow.sklearn import load_model as load_mlflow_model

                model_uri = f"models:/{mlflow_cfg['model_registry_name']}/{mlflow_cfg.get('production_stage', 'Production')}"
                model_current = load_mlflow_model(model_uri)
            except Exception as exc:
                logger.warning("Failed to load production model from registry: %s", exc)

        model_new = result["model"]
        otv_metrics_available = result.get("otv_metrics") and otv_path.exists() and model_current is not None
        if not otv_metrics_available:
            logger.info("No OTV evaluation or no current production model; skipping promotion.")
            status = "skipped"
        else:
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
                if mlflow_cfg.get("model_registry_name") and result.get("mlflow_run_id") and result.get("mlflow_model_uri"):
                    try:
                        import mlflow

                        from mlflow.tracking import MlflowClient

                        client = MlflowClient()
                        model_version = client.create_model_version(
                            mlflow_cfg["model_registry_name"],
                            result["mlflow_model_uri"],
                            run_id=result["mlflow_run_id"],
                        )
                        client.transition_model_version_stage(
                            name=mlflow_cfg["model_registry_name"],
                            version=model_version.version,
                            stage=mlflow_cfg.get("production_stage", "Production"),
                            archive_existing_versions=True,
                        )
                        registered_model_version = model_version.version
                    except Exception as exc:
                        logger.warning("Failed to register model in MLflow: %s", exc)
            else:
                logger.info("New model did not improve by margin; keeping current production.")

        rr = RetrainRun(
            drift_max_psi=drift_max_psi_val,
            drift_severity=drift_severity,
            status=status,
            promoted=promoted,
            old_checkpoint=str(prod_ckpt),
            new_checkpoint=str(result.get("checkpoint_path")) if result else None,
            cohort_id=cohort_id,
            cohort_size=result.get("cohort_size"),
            cohort_weight=cohort_weight,
            max_psi_at_trigger=drift_max_psi_val,
            mlflow_run_id=result.get("mlflow_run_id"),
            mlflow_model_version=registered_model_version,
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
            cohort_id=None,
            cohort_size=None,
            cohort_weight=None,
            max_psi_at_trigger=None,
            mlflow_run_id=None,
            mlflow_model_version=None,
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
