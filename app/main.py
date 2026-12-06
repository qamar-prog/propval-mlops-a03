"""FastAPI service for the PropVal champion model.

Endpoints (service contract):
    GET  /health
    POST /predict
    POST /predict/batch
    GET  /model/info
    GET  /stats
    POST /model/reload
"""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="PropVal Analytics", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": False, "model_version": None}
