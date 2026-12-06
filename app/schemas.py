"""Pydantic v2 request and response models for the PropVal API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PropertyRecord(BaseModel):
    """One California Housing census-block record."""

    MedInc: float = Field(..., gt=0)
    HouseAge: float = Field(..., ge=0)
    AveRooms: float = Field(..., gt=0)
    AveBedrms: float = Field(..., gt=0)
    Population: float = Field(..., gt=0)
    AveOccup: float = Field(..., gt=0)
    Latitude: float = Field(..., ge=32.0, le=42.5)
    Longitude: float = Field(..., ge=-125.0, le=-114.0)


class BatchPredictRequest(BaseModel):
    """Batch of 1 to 50 property records."""

    records: list[PropertyRecord] = Field(..., min_length=1, max_length=50)
