"""Scoring API.

Imports nothing from src/ and needs neither sklearn nor pandas: the artifact
carries plain arrays and serving/encode.py rebuilds the transform in numpy.
Run with:
    uvicorn serving.app:app --port ${PORT:-8000}
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from serving.artifact import DEFAULT_ARTIFACT, load_artifact, score_rows

ARTIFACT_PATH = os.environ.get("ARTIFACT_PATH", str(DEFAULT_ARTIFACT))
MAX_BATCH = 1000

_artifact = None


@asynccontextmanager
async def lifespan(_app):
    """Load the artifact once, at startup. A bad artifact fails the boot."""
    global _artifact
    _artifact = load_artifact(ARTIFACT_PATH)
    ARTIFACT_INFO.labels(artifact_id=_artifact["artifact_id"],
                         model=_artifact["model"]).set(1)
    yield


app = FastAPI(title="Bank marketing scoring API", version="1.0.0",
              lifespan=lifespan)


# The failure mode of this system is not traffic, it is the campaign
# population drifting away from the training window. These three metrics are
# chosen to make that visible: how often rows arrive with levels the model
# never saw, which field causes it, and where the score distribution sits.
PREDICTIONS = Counter("predictions_total", "Rows scored", ["path"])
UNKNOWN_FIELD = Counter("unknown_category_total",
                        "Rows carrying a level unseen in training", ["field"])
SCORE = Histogram("predicted_probability", "Predicted subscription probability",
                  buckets=[0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0])
ARTIFACT_INFO = Gauge("artifact_loaded", "1 when an artifact is serving",
                      ["artifact_id", "model"])


class Customer(BaseModel):
    """One contact record, validated before it reaches the encoder."""
    age: int = Field(ge=18, le=120)
    job: str
    marital: str
    education: str
    default: Literal["yes", "no"]
    balance: float
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]
    contact: str
    day: int = Field(ge=1, le=31)
    month: str
    campaign: int = Field(ge=1)
    pdays: int = Field(ge=-1)
    previous: int = Field(ge=0)
    poutcome: str


class PredictRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=MAX_BATCH)


@app.get("/health")
def health():
    """Reports which artifact is serving, not merely that the process is up."""
    if _artifact is None:
        raise HTTPException(status_code=503, detail="no artifact loaded")
    return {
        "status": "ok",
        "artifact_id": _artifact["artifact_id"],
        "created_at": _artifact["created_at"],
        "model": _artifact["model"],
        "threshold": _artifact["threshold"],
        "feature_set": _artifact["spec"]["feature_set"],
        "features": len(_artifact["coefficients"]),
        "training_window": _artifact["training_window"],
    }


@app.post("/predict")
def predict(request: PredictRequest):
    if _artifact is None:
        raise HTTPException(status_code=503, detail="no artifact loaded")

    rows = [c.model_dump() for c in request.customers]
    results = score_rows(_artifact, rows)

    for r in results:
        PREDICTIONS.labels(path=r["path"]).inc()
        SCORE.observe(r["probability"])
        for field in r["unknown_fields"]:
            UNKNOWN_FIELD.labels(field=field).inc()

    return {"artifact_id": _artifact["artifact_id"],
            "threshold": _artifact["threshold"],
            "predictions": results}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
