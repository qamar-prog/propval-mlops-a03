import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI

from app import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("propval.api")

REQUIRED_METADATA_KEYS = ("model_version", "model_family", "feature_names")


def load_champion() -> dict:
    """Load the champion model and its metadata from disk.

    Returns one dict so the caller can swap it into memory in a single assignment.
    The reload endpoint (later step) reuses this function.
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

    meta = app.state.champion["metadata"]
    logger.info(
        "Champion loaded: version=%s family=%s",
        meta["model_version"],
        meta["model_family"],
    )
    yield
    # Shutdown
    logger.info("Shutting down PropVal API")


app = FastAPI(
    title="PropVal Valuation API",
    description="Serves the Airflow-promoted champion model for California housing valuation.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    meta = app.state.champion["metadata"]
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": meta["model_version"],
    }