import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

app = FastAPI(
    title="Delhi House Price Predictor API",
    description="Predicts residential property prices in Delhi NCR using a Scikit-Learn RandomForest pipeline.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_pipeline: Any = None
metadata_cache: dict[str, Any] = {}


class PredictionRequest(BaseModel):
    locality: str = Field(..., min_length=1, description="Locality in Delhi")
    area: float = Field(..., gt=50, le=100000, description="Property area in sq. ft.")
    bhk: int = Field(..., ge=1, le=20, description="Number of bedrooms (BHK)")
    bathroom: int = Field(..., ge=1, le=20, description="Number of bathrooms")
    parking: int = Field(..., ge=0, le=20, description="Number of parking spaces")
    property_type: str = Field(..., min_length=1, description="Property type (e.g., Apartment, Builder_Floor)")
    furnishing: str = Field(..., min_length=1, description="Furnishing status")
    transaction: str = Field(..., min_length=1, description="Transaction type (e.g., New_Property, Resale)")
    status: str = Field(..., min_length=1, description="Construction status (e.g., Ready_to_move)")


class PredictionResponse(BaseModel):
    price_inr: float
    price_lakhs: float
    price_crores: float
    price_per_sqft_inr: float


@app.on_event("startup")
def load_artifacts() -> None:
    global model_pipeline, metadata_cache
    if MODEL_PATH.exists():
        model_pipeline = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata_cache = json.load(f)


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model_pipeline is not None,
        "metadata_loaded": bool(metadata_cache),
    }


@app.get("/metadata")
def get_metadata() -> dict[str, Any]:
    if not metadata_cache:
        raise HTTPException(
            status_code=503,
            detail="Metadata not found. Run `python train.py` in the backend directory first.",
        )
    return metadata_cache


@app.post("/predict", response_model=PredictionResponse)
def predict_price(payload: PredictionRequest) -> PredictionResponse:
    if model_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Trained model not found. Run `python train.py` in the backend directory first.",
        )

    input_df = pd.DataFrame(
        [
            {
                "Area": float(payload.area),
                "BHK": int(payload.bhk),
                "Bathroom": float(payload.bathroom),
                "Parking": float(payload.parking),
                "Locality": payload.locality.strip(),
                "Type": payload.property_type.strip(),
                "Furnishing": payload.furnishing.strip(),
                "Transaction": payload.transaction.strip(),
                "Status": payload.status.strip(),
            }
        ]
    )

    log_pred = float(model_pipeline.predict(input_df)[0])
    price_inr = float(np.expm1(log_pred))
    price_inr = max(price_inr, 0.0)

    return PredictionResponse(
        price_inr=round(price_inr, 2),
        price_lakhs=round(price_inr / 100_000, 2),
        price_crores=round(price_inr / 10_000_000, 2),
        price_per_sqft_inr=round(price_inr / payload.area, 2),
    )
