"""
FastAPI service for treasury forecasting.

Endpoints:
- GET  /health                    — Health check
- POST /predict                   — 30-day forecast for entity/currency
- GET  /models/info               — Current model metadata
- GET  /exposure/summary          — Latest FX exposure summary
- POST /scenarios                 — Run FX shock scenario

Production features:
- Pydantic input validation
- Structured logging
- Error handling with proper HTTP status codes
- Model loaded once at startup (not per request)
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

from src.models.base import BaseForecaster


# ===================================================================
# Pydantic schemas
# ===================================================================

class PredictRequest(BaseModel):
    entity_id: str = Field(..., description="Entity identifier")
    currency: str = Field(..., description="Currency code (e.g. USD)")
    horizon: int = Field(default=30, ge=1, le=60, description="Forecast horizon in days")


class PredictionRow(BaseModel):
    date: str
    horizon: int
    forecast: float
    lower_95: float
    upper_95: float
    lower_80: float
    upper_80: float


class PredictResponse(BaseModel):
    entity_id: str
    currency: str
    origin_date: str
    predictions: List[PredictionRow]


class ScenarioRequest(BaseModel):
    name: str = Field(..., description="Scenario name")
    shocks: Dict[str, float] = Field(..., description="FX pair → shock magnitude")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None


# ===================================================================
# App initialization
# ===================================================================

app = FastAPI(
    title="Treasury Forecast API",
    description="30-day cash-flow forecasting & FX risk analysis",
    version="1.0.0",
)

# Global state
_model: Optional[BaseForecaster] = None
_metadata: Optional[dict] = None
_predictions_cache: Optional[pd.DataFrame] = None


def _load_artifacts():
    """Load model and cached predictions at startup."""
    global _model, _metadata, _predictions_cache

    config_path = Path("configs/config.yaml")
    if not config_path.exists():
        logger.warning("Config not found — API starting without model")
        return

    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_dir = Path(config["paths"]["models"])
    meta_path = model_dir / "metadata.json"

    if not meta_path.exists():
        logger.warning("No trained model found — run training pipeline first")
        return

    with open(meta_path) as f:
        _metadata = json.load(f)

    model_file = model_dir / f"{_metadata['model_name']}_model.joblib"
    if model_file.exists():
        _model = BaseForecaster.load(str(model_file))
        logger.info(f"Model loaded: {_metadata['model_name']}")

    # Load cached predictions
    pred_path = Path(config["paths"]["predictions"]) / "forecasts.csv"
    if pred_path.exists():
        _predictions_cache = pd.read_csv(pred_path)
        logger.info(f"Loaded {len(_predictions_cache)} cached predictions")


@app.on_event("startup")
async def startup():
    _load_artifacts()


# ===================================================================
# Endpoints
# ===================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=_model is not None,
        model_name=_metadata["model_name"] if _metadata else None,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Return cached predictions for the given entity/currency."""
    if _predictions_cache is None:
        raise HTTPException(
            status_code=503,
            detail="No predictions available. Run the prediction pipeline first."
        )

    mask = (
        (_predictions_cache["entity_id"] == request.entity_id) &
        (_predictions_cache["currency"] == request.currency)
    )
    filtered = _predictions_cache[mask]

    if filtered.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No predictions for entity={request.entity_id}, currency={request.currency}"
        )

    # Limit to requested horizon
    filtered = filtered[filtered["horizon"] <= request.horizon]

    predictions = [
        PredictionRow(
            date=str(row["date"]),
            horizon=int(row["horizon"]),
            forecast=round(float(row["forecast"]), 2),
            lower_95=round(float(row["lower_95"]), 2),
            upper_95=round(float(row["upper_95"]), 2),
            lower_80=round(float(row["lower_80"]), 2),
            upper_80=round(float(row["upper_80"]), 2),
        )
        for _, row in filtered.iterrows()
    ]

    origin_date = str(filtered["origin_date"].iloc[0]) if "origin_date" in filtered.columns else "unknown"

    return PredictResponse(
        entity_id=request.entity_id,
        currency=request.currency,
        origin_date=origin_date,
        predictions=predictions,
    )


@app.get("/models/info")
async def model_info():
    if _metadata is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    return _metadata


@app.get("/exposure/summary")
async def exposure_summary():
    """Return latest FX exposure summary."""
    config_path = Path("configs/config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    summary_path = Path(config["paths"]["predictions"]) / "exposure_summary.csv"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="No exposure data available")

    df = pd.read_csv(summary_path)
    return df.to_dict(orient="records")


@app.get("/")
async def root():
    return {
        "service": "Treasury Forecast API",
        "version": "1.0.0",
        "docs": "/docs",
    }
