"""Business logic: transform request, run model, build decision, log to DB."""
from datetime import datetime
from typing import Any, Optional, Tuple

import pandas as pd

from src.features.preprocessing import transform_features

DECISION_THRESHOLDS = [(0, 30, "low"), (30, 60, "medium"), (60, 100, "high")]


def risk_score_to_decision(risk_score: float) -> str:
    """Map RiskScore to decision bucket."""
    for low, high, label in DECISION_THRESHOLDS:
        if low <= risk_score < high:
            return label
    return "high" if risk_score >= 60 else "low"


def predict_and_log(
    model: Any,
    preprocessors_dir: Any,
    request_dict: dict,
    db_session: Any,
    model_version: str = "v0",
) -> Tuple[float, str, Optional[int], Optional[int]]:
    """
    Transform request -> predict -> decision. Log request and prediction to DB.
    Returns (risk_score, decision, request_id, prediction_id).
    """
    from db.models import Request, Prediction

    df = pd.DataFrame([request_dict])
    X = transform_features(df, preprocessors_dir=preprocessors_dir, fill_missing=True)
    risk_score = float(model.predict(X)[0])
    decision = risk_score_to_decision(risk_score)

    import json
    req = Request(payload=json.dumps(request_dict))
    db_session.add(req)
    db_session.commit()
    db_session.refresh(req)

    pred = Prediction(
        request_id=req.id,
        risk_score=risk_score,
        decision=decision,
        model_version=model_version,
    )
    db_session.add(pred)
    db_session.commit()
    db_session.refresh(pred)
    return risk_score, decision, req.id, pred.id
