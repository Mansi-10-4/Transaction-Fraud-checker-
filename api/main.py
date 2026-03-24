"""
api/main.py - FastAPI REST API for fraud detection inference.

Endpoints:
  GET  /           — root redirect
  GET  /health     — health check + model info
  POST /predict    — single transaction prediction
  POST /predict/batch — batch predictions

Run with:
  uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import logging
from typing import Dict, List, Optional, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import predict_single, predict_batch, load_artifacts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Real-time credit card fraud detection API. "
        "Submit transaction features and receive a fraud probability score."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class TransactionFeatures(BaseModel):
    """Single transaction. All V1-V28 are PCA-transformed features."""
    Time:   float = Field(default=0.0,   description="Seconds elapsed since first transaction")
    Amount: float = Field(default=100.0, description="Transaction amount (USD)")

    # PCA components V1–V28
    V1: float = 0.0;  V2: float = 0.0;  V3: float = 0.0;  V4: float = 0.0
    V5: float = 0.0;  V6: float = 0.0;  V7: float = 0.0;  V8: float = 0.0
    V9: float = 0.0;  V10: float = 0.0; V11: float = 0.0; V12: float = 0.0
    V13: float = 0.0; V14: float = 0.0; V15: float = 0.0; V16: float = 0.0
    V17: float = 0.0; V18: float = 0.0; V19: float = 0.0; V20: float = 0.0
    V21: float = 0.0; V22: float = 0.0; V23: float = 0.0; V24: float = 0.0
    V25: float = 0.0; V26: float = 0.0; V27: float = 0.0; V28: float = 0.0

    # Optional engineered features (will be inferred if not provided)
    amount_zscore:        Optional[float] = None
    hour_of_day:          Optional[float] = None
    is_night:             Optional[float] = None
    user_avg_amount:      Optional[float] = None
    amount_deviation:     Optional[float] = None
    rolling_mean_amount:  Optional[float] = None
    rolling_std_amount:   Optional[float] = None
    tx_frequency:         Optional[float] = None

    @validator("Amount")
    def amount_must_be_positive(cls, v):
        if v < 0:
            raise ValueError("Amount must be non-negative")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 50000,
                "Amount": 149.62,
                "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
                "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
                "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
                "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
                "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
                "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
                "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
            }
        }


class PredictionResponse(BaseModel):
    label:       str   = Field(description="'fraud' or 'legitimate'")
    probability: float = Field(description="P(fraud), 0–1")
    fraud:       bool  = Field(description="True if classified as fraud")
    risk_level:  str   = Field(description="LOW / MEDIUM / HIGH / CRITICAL")


class BatchRequest(BaseModel):
    transactions: List[TransactionFeatures]


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    total:       int
    fraud_count: int


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    model_info:   Optional[str] = None


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _risk_level(prob: float) -> str:
    if prob < 0.25:  return "LOW"
    if prob < 0.50:  return "MEDIUM"
    if prob < 0.75:  return "HIGH"
    return "CRITICAL"


def _enrich_features(tx: TransactionFeatures) -> dict:
    """Fill in engineered features if caller didn't provide them."""
    data = tx.dict()
    amt = data["Amount"]

    if data.get("amount_zscore") is None:
        data["amount_zscore"] = 0.0   # neutral (will be re-scaled anyway)
    if data.get("hour_of_day") is None:
        hour = int((data["Time"] % 86400) / 3600)
        data["hour_of_day"] = float(hour)
        data["is_night"] = 1.0 if (hour < 6 or hour >= 22) else 0.0
    if data.get("user_avg_amount") is None:
        data["user_avg_amount"] = amt
    if data.get("amount_deviation") is None:
        data["amount_deviation"] = 0.0
    if data.get("rolling_mean_amount") is None:
        data["rolling_mean_amount"] = amt
    if data.get("rolling_std_amount") is None:
        data["rolling_std_amount"] = 0.0
    if data.get("tx_frequency") is None:
        data["tx_frequency"] = 1.0

    return data


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root():
    return JSONResponse({"message": "Fraud Detection API — visit /docs for Swagger UI"})


@app.get("/health", response_model=HealthResponse, tags=["Utility"])
async def health_check():
    """Check whether the API is running and the model is loaded."""
    try:
        model, scaler, features = load_artifacts()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_info=f"{type(model).__name__} | {len(features)} features",
        )
    except FileNotFoundError as e:
        return HealthResponse(
            status="model_not_found",
            model_loaded=False,
            model_info=str(e),
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(tx: TransactionFeatures):
    """
    Predict whether a single transaction is fraudulent.

    Returns fraud probability and risk level (LOW / MEDIUM / HIGH / CRITICAL).
    """
    try:
        data = _enrich_features(tx)
        result = predict_single(data)
        return PredictionResponse(
            label=result["label"],
            probability=result["probability"],
            fraud=result["fraud"],
            risk_level=_risk_level(result["probability"]),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
async def predict_batch_endpoint(req: BatchRequest):
    """
    Predict fraud for a batch of transactions (max 1000 per request).
    """
    if len(req.transactions) > 1000:
        raise HTTPException(status_code=422, detail="Max 1000 transactions per batch request.")

    try:
        enriched = [_enrich_features(tx) for tx in req.transactions]
        raw_results = predict_batch(enriched)

        predictions = [
            PredictionResponse(
                label=r["label"],
                probability=r["probability"],
                fraud=r["fraud"],
                risk_level=_risk_level(r["probability"]),
            )
            for r in raw_results
        ]
        fraud_count = sum(1 for p in predictions if p.fraud)
        return BatchResponse(
            predictions=predictions,
            total=len(predictions),
            fraud_count=fraud_count,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail=str(e))
