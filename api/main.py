"""FastAPI app: predict, health, drift-status. Uses shared preprocessing and production model."""
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, List

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from api.schemas import (
    PredictRequest,
    PredictResponse,
    HealthResponse,
    DriftStatusResponse,
    RetrainRunResponse,
)
from api.deps import get_config, load_production_model, get_preprocessors_dir, get_db
from api.services import predict_and_log
from src.utils.logger import get_logger
from src.utils.runtime_state import reset_runtime_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and preprocessors at startup."""
    try:
        from db.session import init_db
        init_db()
        app.state.model = load_production_model()
        app.state.preprocessors_dir = get_preprocessors_dir()
        cfg = get_config()
        mlflow_cfg = cfg.get("mlflow", {})
        registry_name = mlflow_cfg.get("model_registry_name")
        if registry_name:
            stage = mlflow_cfg.get("production_stage", "Production")
            app.state.model_version = f"{registry_name}/{stage}"
        else:
            app.state.model_version = "v0"
    except Exception as e:
        app.state.model = None
        app.state.preprocessors_dir = None
        app.state.model_version = None
        raise RuntimeError(f"Failed to load production model: {e}") from e
    yield
    # shutdown: nothing to do


logger = get_logger(__name__)
app = FastAPI(title="Credit Risk API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as f:
        header = next(f, None)
        if header is None:
            return 0
        return sum(1 for _ in f)


@app.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest,
    db: Session = Depends(get_db),
):
    """Predict RiskScore and decision from baseline features. Logs request and prediction to DB."""
    from datetime import datetime
    model = app.state.model
    preprocessors_dir = app.state.preprocessors_dir
    version = getattr(app.state, "model_version", "v0")
    request_dict = body.model_dump()
    risk_score, decision, _, _ = predict_and_log(
        model, preprocessors_dir, request_dict, db, model_version=version
    )
    return PredictResponse(
        risk_score=risk_score,
        decision=decision,
        model_version=version,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_version=getattr(app.state, "model_version", None),
    )


@app.get("/drift-status", response_model=DriftStatusResponse)
def drift_status(config: dict = Depends(get_config)):
    """Latest drift summary and cohort readiness."""
    pipeline_cfg = config.get("pipeline", {})
    cohort_cfg = config.get("cohort", {})
    status_path = Path(pipeline_cfg.get("drift_status_path", "outputs/drift_status.json"))
    summary = {}
    if status_path.exists():
        try:
            with status_path.open() as f:
                summary = json.load(f)
        except Exception as exc:
            logger.warning("Unable to read drift status file: %s", exc)
    severity = summary.get("severity") or "none"
    labeled_csv = Path(cohort_cfg.get("drifted_cohort_csv", "data/drifted_cohort_labeled.csv"))
    labeled_size = _count_csv_rows(labeled_csv)
    min_required = int(cohort_cfg.get("min_labeled_cohort_size", 0))
    cohort_status = None
    if severity == "significant":
        cohort_status = "eligible" if labeled_size >= min_required else "collecting_labels"

    return DriftStatusResponse(
        max_psi=summary.get("max_psi"),
        severity=severity,
        window_size=summary.get("window_size"),
        request_count=summary.get("request_count"),
        window_start=summary.get("window_start"),
        window_end=summary.get("window_end"),
        cohort_id=summary.get("cohort_id"),
        labeled_cohort_size=labeled_size,
        min_labeled_cohort_size=min_required,
        cohort_status=cohort_status,
        updated_at=summary.get("updated_at"),
    )


@app.get("/retrain-history", response_model=List[RetrainRunResponse])
def retrain_history(limit: int = 20, db: Session = Depends(get_db)):
    """Recent retraining runs and promotion outcomes."""
    import json
    from db.models import RetrainRun

    rows = (
        db.query(RetrainRun)
        .order_by(RetrainRun.created_at.desc())
        .limit(limit)
        .all()
    )
    results: List[RetrainRunResponse] = []
    for r in rows:
        metrics = None
        if r.metrics_json:
            try:
                metrics = json.loads(r.metrics_json)
            except Exception:
                metrics = None
        results.append(
            RetrainRunResponse(
                id=r.id,
                drift_max_psi=r.drift_max_psi,
                drift_severity=r.drift_severity,
                status=r.status,
                promoted=r.promoted,
                old_checkpoint=r.old_checkpoint,
                new_checkpoint=r.new_checkpoint,
                cohort_id=r.cohort_id,
                cohort_size=r.cohort_size,
                cohort_weight=r.cohort_weight,
                max_psi_at_trigger=r.max_psi_at_trigger,
                mlflow_run_id=r.mlflow_run_id,
                mlflow_model_version=r.mlflow_model_version,
                metrics=metrics,
                error=r.error,
                created_at=r.created_at.isoformat() if r.created_at else None,
            )
        )
    return results


@app.post("/admin/reset-runtime")
def reset_runtime_endpoint(
    confirm: bool = Query(False, description="Must be true to proceed."),
    config: dict = Depends(get_config),
):
    """Development helper; must be explicitly enabled and confirmed."""
    api_cfg = config.get("api", {})
    if not api_cfg.get("enable_admin_endpoints"):
        raise HTTPException(status_code=404, detail="Admin endpoints disabled in this environment.")
    if not confirm:
        raise HTTPException(status_code=400, detail="Please call with ?confirm=true to reset runtime state.")
    reset_runtime_state()
    return {"status": "runtime reset"}
