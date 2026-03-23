"""FastAPI app: predict, health, drift-status. Uses shared preprocessing and production model."""
from contextlib import asynccontextmanager
from typing import Any, List

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from api.schemas import PredictRequest, PredictResponse, HealthResponse, DriftStatusResponse, RetrainRunResponse
from api.deps import get_config, load_production_model, get_preprocessors_dir, get_db
from api.services import predict_and_log


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and preprocessors at startup."""
    try:
        from db.session import init_db
        init_db()
        app.state.model = load_production_model()
        app.state.preprocessors_dir = get_preprocessors_dir()
        app.state.model_version = "v0"
    except Exception as e:
        app.state.model = None
        app.state.preprocessors_dir = None
        app.state.model_version = None
        raise RuntimeError(f"Failed to load production model: {e}") from e
    yield
    # shutdown: nothing to do


app = FastAPI(title="Credit Risk API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
def drift_status(db: Session = Depends(get_db)):
    """Latest window drift status from drift_metrics."""
    from db.models import DriftMetric
    row = db.query(DriftMetric).order_by(DriftMetric.created_at.desc()).first()
    if row is None:
        return DriftStatusResponse()
    return DriftStatusResponse(
        max_psi=row.max_psi,
        severity=row.severity,
        window_size=row.window_size,
        created_at=row.created_at.isoformat() if row.created_at else None,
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
                metrics=metrics,
                error=r.error,
                created_at=r.created_at.isoformat() if r.created_at else None,
            )
        )
    return results
