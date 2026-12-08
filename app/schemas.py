from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class HousingFeatures(BaseModel):
    """One California housing record. Field names match the dataset exactly."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984126984126984,
                "AveBedrms": 1.0238095238095237,
                "Population": 322.0,
                "AveOccup": 2.5555555555555554,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    )

    MedInc: float = Field(..., gt=0, le=20, allow_inf_nan=False, description="Median income (tens of thousands of USD)")
    HouseAge: float = Field(..., ge=0, le=100, allow_inf_nan=False, description="Median house age in years")
    AveRooms: float = Field(..., gt=0, le=200, allow_inf_nan=False, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=100, allow_inf_nan=False, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, le=100000, allow_inf_nan=False, description="Block group population")
    AveOccup: float = Field(..., gt=0, le=2000, allow_inf_nan=False, description="Average household occupancy")
    Latitude: float = Field(..., ge=32.0, le=42.5, allow_inf_nan=False, description="California latitude")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, allow_inf_nan=False, description="California longitude")


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchRequest(BaseModel):
    records: list[HousingFeatures] = Field(..., min_length=1, max_length=50)


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predictions: list[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    model_family: str
    feature_names: list[str]
    rmse: float
    mae: float
    r2: float
    promoted_at: Optional[str] = None


class StatsResponse(BaseModel):
    total_predictions_served: int
    mean_latency_ms: float
    started_at: str
    batch_summary: Optional[dict] = None


class ReloadResponse(BaseModel):
    status: str
    previous_version: str
    new_version: str