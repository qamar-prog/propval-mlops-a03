import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app import config
from app.schemas import (
    BatchPredictionResponse,
    BatchRequest,
    BatchSummary,
    HousingFeatures,
    ModelInfoResponse,
    PredictionResponse,
    ReloadResponse,
    StatsResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("propval.api")

REQUIRED_METADATA_KEYS = ("model_version", "model_family", "feature_names")

# Serializes appends so concurrent requests cannot interleave partial lines
_audit_lock = threading.Lock()


def load_champion() -> dict:
    """Load the champion model and its metadata from disk.

    Returns one dict so callers can swap it into memory with a single assignment.
    """
    model_path = Path(config.MODEL_PATH)
    metadata_path = Path(config.METADATA_PATH)

    for path in (model_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Champion artifact not found: {path.resolve()}")

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ValueError(f"{metadata_path} is missing required keys: {missing}")

    return {
        "model": model,
        "metadata": metadata,
        "loaded_at": datetime.now(timezone.utc).isoformat(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load the champion once. If it is missing, fail fast with a clear message.
    try:
        app.state.champion = load_champion()
    except Exception as exc:
        logger.error("Startup failed: cannot load champion artifacts. %s", exc)
        raise RuntimeError(f"Champion artifacts could not be loaded: {exc}") from exc

    app.state.started_at = datetime.now(timezone.utc)
    meta = app.state.champion["metadata"]
    logger.info(
        "Champion loaded: version=%s family=%s",
        meta["model_version"],
        meta["model_family"],
    )
    yield
    logger.info("Shutting down PropVal API")


app = FastAPI(
    title="PropVal Valuation API",
    description="Serves the Airflow-promoted champion model for California housing valuation.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _predict(champion: dict, records: list[HousingFeatures]) -> list[float]:
    """Run local inference. Column order comes from the champion's own metadata."""
    feature_names = champion["metadata"]["feature_names"]
    frame = pd.DataFrame([r.model_dump() for r in records])[feature_names]
    return [float(v) for v in champion["model"].predict(frame)]


def _inference_mode() -> str:
    """Return local or sagemaker. Local stays the fallback when the env var is unset."""
    mode = (config.INFERENCE_MODE or "local").strip().lower()
    if mode == "local":
        return "local"
    if mode != "sagemaker":
        raise HTTPException(status_code=500, detail=f"Unsupported INFERENCE_MODE: {config.INFERENCE_MODE}")
    if not config.SAGEMAKER_ENDPOINT_NAME or not config.AWS_REGION:
        raise HTTPException(
            status_code=500,
            detail="INFERENCE_MODE=sagemaker requires SAGEMAKER_ENDPOINT_NAME and AWS_REGION",
        )
    return "sagemaker"


def _predict_sagemaker(records: list[HousingFeatures]) -> list[float]:
    """Forward records to the serverless endpoint. Credentials come from the EC2 role, not from Git."""
    import boto3

    payload = {"records": [record.model_dump() for record in records]}
    runtime = boto3.client("sagemaker-runtime", region_name=config.AWS_REGION)
    try:
        response = runtime.invoke_endpoint(
            EndpointName=config.SAGEMAKER_ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload),
        )
        body = json.loads(response["Body"].read().decode("utf-8"))
        return [float(value) for value in body["predictions"]]
    except Exception as exc:
        logger.error("SageMaker invoke failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"SageMaker inference failed: {exc}") from exc


def _score(champion: dict, records: list[HousingFeatures]) -> tuple[list[float], str]:
    source = _inference_mode()
    if source == "sagemaker":
        return _predict_sagemaker(records), source
    return _predict(champion, records), source


def append_audit_log(entry: dict) -> None:
    """Append one JSON line to the audit log. Runs as a background task, after the response."""
    try:
        path = Path(config.PREDICTION_LOG_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry)
        with _audit_lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:  # a logging failure must never break serving
        logger.error("Could not write audit log entry: %s", exc)


def _read_serving_stats() -> tuple[int, float]:
    """Total predictions served since startup and mean request latency, from the audit log."""
    path = Path(config.PREDICTION_LOG_PATH)
    if not path.is_file():
        return 0, 0.0

    started_at = app.state.started_at
    total = 0
    latencies: list[float] = []

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                timestamp = datetime.fromisoformat(entry["timestamp"])
                latency = float(entry["latency_ms"])
                count = int(entry.get("batch_size", 1))
            except (ValueError, KeyError, TypeError):
                continue  # skip malformed lines instead of failing /stats
            if timestamp < started_at:
                continue
            total += count
            latencies.append(latency)

    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    return total, mean_latency


def _read_batch_summary() -> Optional[dict]:
    path = Path(config.BATCH_STATS_PATH)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    meta = app.state.champion["metadata"]
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": meta["model_version"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HousingFeatures, background_tasks: BackgroundTasks) -> PredictionResponse:
    champion = app.state.champion  # read once so a reload mid-request cannot mix versions

    start = time.perf_counter()
    values, source = _score(champion, [features])
    value = round(values[0], 4)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    version = champion["metadata"]["model_version"]

    # Runs after the response is sent, so it adds no latency for the client
    background_tasks.add_task(
        append_audit_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict",
            "model_version": version,
            "latency_ms": latency_ms,
            "predicted_value": value,
        },
    )

    return PredictionResponse(
        predicted_median_value=value,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchRequest, background_tasks: BackgroundTasks) -> BatchPredictionResponse:
    champion = app.state.champion

    start = time.perf_counter()
    values, source = _score(champion, payload.records)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    version = champion["metadata"]["model_version"]

    predictions = [round(v, 4) for v in values]

    background_tasks.add_task(
        append_audit_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict/batch",
            "model_version": version,
            "latency_ms": latency_ms,
            "batch_size": len(predictions),
        },
    )

    return BatchPredictionResponse(
        predictions=predictions,
        summary=BatchSummary(
            count=len(predictions),
            mean=round(sum(predictions) / len(predictions), 4),
            min=min(predictions),
            max=max(predictions),
        ),
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    meta = app.state.champion["metadata"]
    return ModelInfoResponse(
        model_version=meta["model_version"],
        model_family=meta["model_family"],
        feature_names=meta["feature_names"],
        rmse=meta["rmse"],
        mae=meta["mae"],
        r2=meta["r2"],
        # Promoted models carry promoted_at; the baseline only has trained_at
        promoted_at=meta.get("promoted_at") or meta.get("trained_at"),
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    total, mean_latency = _read_serving_stats()
    return StatsResponse(
        total_predictions_served=total,
        mean_latency_ms=mean_latency,
        started_at=app.state.started_at.isoformat(),
        batch_summary=_read_batch_summary(),
    )


@app.post("/model/reload", response_model=ReloadResponse)
def reload_model() -> ReloadResponse:
    previous_version = app.state.champion["metadata"]["model_version"]
    try:
        new_champion = load_champion()
    except Exception as exc:
        # Keep serving the old model if the new artifacts are unreadable
        logger.error("Reload failed, keeping version %s: %s", previous_version, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Reload failed; still serving version {previous_version}: {exc}",
        ) from exc

    app.state.champion = new_champion  # single assignment swaps model and metadata together
    new_version = new_champion["metadata"]["model_version"]
    logger.info("Model reloaded: %s -> %s", previous_version, new_version)
    return ReloadResponse(status="reloaded", previous_version=previous_version, new_version=new_version)