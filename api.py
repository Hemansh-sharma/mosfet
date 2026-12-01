"""Local HTTP interface for the MOSFET surrogate and transfer-curve UI."""

from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

from characteristics import extract_characteristics
from config import (
    DEFAULT_TEMPERATURE_K,
    MODEL_PATH,
    PARAMETER_RANGES,
    TRANSFER_VDS_V,
    TRANSFER_VGS_POINTS,
)
from predict import generate_transfer_curve, load_model, predict_current, validate_inputs

app = FastAPI(
    title="Synthetic MOSFET Surrogate",
    description="Local-only API for a model trained on the documented synthetic generator.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel_length_nm: float
    channel_width_um: float
    oxide_thickness_nm: float
    channel_doping_cm3: float
    vgs_v: float
    vds_v: float
    temperature_k: float


class CurveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel_length_nm: float
    channel_width_um: float
    oxide_thickness_nm: float
    channel_doping_cm3: float
    vds_v: float = TRANSFER_VDS_V
    temperature_k: float = DEFAULT_TEMPERATURE_K
    points: int = TRANSFER_VGS_POINTS


@lru_cache(maxsize=1)
def _require_model() -> dict:
    return load_model(MODEL_PATH)


def _validate_curve_request(request: CurveRequest) -> dict[str, float]:
    values = request.model_dump()
    points = values.pop("points")
    if points < 3 or points > 301:
        raise HTTPException(status_code=422, detail="points must be between 3 and 301")
    for name in ("vds_v", "temperature_k"):
        low, high = PARAMETER_RANGES[name]
        value = values[name]
        if not np.isfinite(value) or not low <= value <= high:
            raise HTTPException(
                status_code=422,
                detail=f"{name} must be finite and in [{low}, {high}]",
            )
    device = {name: values[name] for name in (
        "channel_length_nm", "channel_width_um", "oxide_thickness_nm", "channel_doping_cm3"
    )}
    for name, value in device.items():
        low, high = PARAMETER_RANGES[name]
        if not np.isfinite(value) or not low <= value <= high:
            raise HTTPException(
                status_code=422,
                detail=f"{name} must be finite and in [{low}, {high}]",
            )
    values["points"] = points
    return values


@app.get("/api/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ready" if MODEL_PATH.is_file() else "model_missing",
        "model_available": MODEL_PATH.is_file(),
        "scientific_scope": "synthetic generator only; not validated against silicon or TCAD",
    }


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, float | str]:
    try:
        _require_model()
        inputs = validate_inputs(request.model_dump())
        current_a = predict_current(inputs, MODEL_PATH)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"id_a": current_a, "unit": "A"}


@app.post("/api/curve")
def transfer_curve(request: CurveRequest) -> dict:
    values = _validate_curve_request(request)
    device = {name: values[name] for name in (
        "channel_length_nm", "channel_width_um", "oxide_thickness_nm", "channel_doping_cm3"
    )}
    try:
        _require_model()
        predicted, reference = generate_transfer_curve(
            device,
            vds_v=values["vds_v"],
            temperature_k=values["temperature_k"],
            points=values["points"],
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    characteristics = extract_characteristics(
        predicted,
        values["channel_length_nm"],
        values["channel_width_um"],
    )
    return {
        "vds_v": values["vds_v"],
        "temperature_k": values["temperature_k"],
        "predicted": predicted.to_dict(orient="records"),
        "reference": reference.to_dict(orient="records"),
        "characteristics": characteristics,
    }
