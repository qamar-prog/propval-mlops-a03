"""Lightweight Lambda proxy in front of the PropVal API."""

from __future__ import annotations

from typing import Any


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Forward an API Gateway event to the FastAPI service."""
    return {"statusCode": 501, "body": "Lambda proxy is not implemented yet."}
