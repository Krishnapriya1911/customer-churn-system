"""
api/app.py
──────────
FastAPI backend for the Customer Churn Prediction System.

Endpoints
─────────
  GET  /                 → service info
  GET  /health           → liveness probe
  POST /predict          → single-customer churn score
  POST /predict/batch    → batch scoring (up to 1 000 customers)

Run
───
    uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import sys
import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import ChurnPredictor
from utils.helpers import (
    API_TITLE,
    API_VERSION,
    CONTRACT_TYPES,
    GENDERS,
    INTERNET_SERVICES,
    PAYMENT_METHODS,
    get_logger,
    model_exists,
)

logger = get_logger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "Production REST API for predicting customer churn probability. "
        "Returns a probability score and risk level (High / Medium / Low)."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singleton predictor (loaded once at startup) ───────────────────────────────
_predictor: Optional[ChurnPredictor] = None


@app.on_event("startup")
async def startup() -> None:
    global _predictor
    if model_exists():
        try:
            _predictor = ChurnPredictor()
            logger.info("Model loaded at startup.")
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
    else:
        logger.warning(
            "Model artefacts not found — run `python src/train.py` first."
        )


# ── Request / Response schemas ────────────────────────────────────────────────

class CustomerIn(BaseModel):
    """Input features for one customer — mirrors the training schema exactly."""

    tenure:              int   = Field(..., ge=0,   le=200,  description="Months with the company")
    monthly_charges:     float = Field(..., ge=0,   le=500,  description="Monthly bill (USD)")
    total_charges:       float = Field(..., ge=0,            description="Cumulative spend (USD)")
    num_products:        int   = Field(..., ge=1,   le=10,   description="Subscribed products count")
    support_calls:       int   = Field(..., ge=0,   le=50,   description="Support calls in 12 months")
    usage_gb:            float = Field(..., ge=0,            description="Monthly data usage (GB)")
    avg_call_duration:   float = Field(..., ge=0,            description="Avg call duration (minutes)")
    payment_delay_days:  int   = Field(..., ge=0,            description="Avg days late on payment")
    contract_type:       str   = Field(..., description="Month-to-Month | One-Year | Two-Year")
    payment_method:      str   = Field(..., description="Electronic Check | Mailed Check | Bank Transfer | Credit Card")
    internet_service:    str   = Field(..., description="DSL | Fiber Optic | No")
    gender:              str   = Field(..., description="Male | Female")

    @field_validator("contract_type")
    @classmethod
    def _val_contract(cls, v: str) -> str:
        if v not in CONTRACT_TYPES:
            raise ValueError(f"Must be one of {CONTRACT_TYPES}")
        return v

    @field_validator("payment_method")
    @classmethod
    def _val_payment(cls, v: str) -> str:
        if v not in PAYMENT_METHODS:
            raise ValueError(f"Must be one of {PAYMENT_METHODS}")
        return v

    @field_validator("internet_service")
    @classmethod
    def _val_internet(cls, v: str) -> str:
        if v not in INTERNET_SERVICES:
            raise ValueError(f"Must be one of {INTERNET_SERVICES}")
        return v

    @field_validator("gender")
    @classmethod
    def _val_gender(cls, v: str) -> str:
        if v not in GENDERS:
            raise ValueError(f"Must be one of {GENDERS}")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "tenure": 12, "monthly_charges": 79.5, "total_charges": 954.0,
                "num_products": 2, "support_calls": 4, "usage_gb": 55.0,
                "avg_call_duration": 8.5, "payment_delay_days": 12,
                "contract_type": "Month-to-Month", "payment_method": "Electronic Check",
                "internet_service": "Fiber Optic", "gender": "Female",
            }
        }
    }


class PredictionOut(BaseModel):
    churn_probability: float = Field(..., description="Probability of churn [0.0 – 1.0]")
    risk_level:        str   = Field(..., description="High | Medium | Low")
    churn_prediction:  int   = Field(..., description="1 = churn, 0 = stay")
    model_version:     str   = Field(..., description="API/model version")


class BatchRequest(BaseModel):
    customers: List[CustomerIn] = Field(
        ..., min_length=1, max_length=1000,
        description="List of customer feature objects (1–1 000)"
    )


class BatchOut(BaseModel):
    predictions:   List[Dict[str, Any]]
    total:         int
    high_risk:     int
    medium_risk:   int
    low_risk:      int
    model_version: str


# ── Middleware: request timing ────────────────────────────────────────────────

@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    t0  = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Response-Time"] = f"{(time.perf_counter()-t0)*1000:.1f}ms"
    return resp


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
async def root():
    """API welcome + metadata."""
    return {
        "service": API_TITLE,
        "version": API_VERSION,
        "status":  "running",
        "docs":    "/docs",
        "model_ready": _predictor is not None,
    }


@app.get("/health", tags=["Info"])
async def health():
    """Liveness probe — used by the Streamlit status indicator."""
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python src/train.py` first.",
        )
    return {"status": "healthy", "model_loaded": True, "version": API_VERSION}


@app.post("/predict", response_model=PredictionOut, tags=["Prediction"])
async def predict(customer: CustomerIn):
    """
    Predict churn probability for a **single** customer.

    Returns:
    - **churn_probability** : float in [0, 1]
    - **risk_level**        : High (≥0.65) | Medium (≥0.35) | Low
    - **churn_prediction**  : 1 = churn, 0 = stay
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        result = _predictor.predict_one(customer.model_dump())
        logger.info("Predict → prob=%.4f  risk=%s", result["churn_probability"], result["risk_level"])
        return PredictionOut(**result, model_version=API_VERSION)
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/batch", response_model=BatchOut, tags=["Prediction"])
async def predict_batch(batch: BatchRequest):
    """
    Score up to **1 000** customers in a single call.

    Returns individual predictions plus a High / Medium / Low risk summary.
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        df      = pd.DataFrame([c.model_dump() for c in batch.customers])
        results = _predictor.predict_batch(df)

        preds = results[["churn_probability", "risk_level", "churn_prediction"]].to_dict("records")
        counts = results["risk_level"].value_counts().to_dict()

        logger.info(
            "Batch → %d records | H=%d M=%d L=%d",
            len(preds), counts.get("High",0), counts.get("Medium",0), counts.get("Low",0),
        )
        return BatchOut(
            predictions=preds,
            total=len(preds),
            high_risk=counts.get("High", 0),
            medium_risk=counts.get("Medium", 0),
            low_risk=counts.get("Low", 0),
            model_version=API_VERSION,
        )
    except Exception as exc:
        logger.exception("Batch error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Error handlers ────────────────────────────────────────────────────────────

@app.exception_handler(404)
async def not_found(request: Request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": "Endpoint not found. See /docs for available routes."},
    )

@app.exception_handler(422)
async def validation_error(request: Request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation error — check your payload.", "errors": exc.errors()},
    )


# ── Dev entry-point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
