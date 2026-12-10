"""Lambda Function URL proxy in front of the PropVal API on EC2.

The managed Python 3.12/3.13 runtime is enough: this file uses only the
standard library. Set the environment variable EC2_API_URL to
http://<EC2_PUBLIC_IP>:8000. Do not put that address in Git.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def _response(status: int, payload: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _record_from_event(event: dict) -> dict:
    """Read a Function URL body. A bare JSON object is accepted for console tests."""
    body = event.get("body", event)
    if event.get("isBase64Encoded") and isinstance(body, str):
        body = base64.b64decode(body).decode("utf-8")
    if isinstance(body, str):
        if not body.strip():
            raise ValueError("Request body is empty")
        parsed = json.loads(body)
    elif isinstance(body, dict):
        parsed = body
    else:
        raise ValueError("Request body must be a JSON object")
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


def lambda_handler(event, context):
    ec2_api_url = os.environ.get("EC2_API_URL", "").strip().rstrip("/")
    if not ec2_api_url:
        print("status=500 latency_ms=0 error=EC2_API_URL is not set")
        return _response(500, {"error": "EC2_API_URL environment variable is not set"})

    try:
        record = _record_from_event(event if isinstance(event, dict) else {})
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"status=400 latency_ms=0 error={exc}")
        return _response(400, {"error": f"Invalid JSON body: {exc}"})

    missing = [name for name in FEATURES if name not in record]
    if missing:
        message = f"Missing required features: {', '.join(missing)}"
        print(f"status=400 latency_ms=0 error={message}")
        return _response(400, {"error": message})

    payload = json.dumps({name: record[name] for name in FEATURES}).encode("utf-8")
    target = f"{ec2_api_url}/predict"
    request = urllib.request.Request(
        target,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            raw = response.read().decode("utf-8")
            status = response.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        status = exc.code
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        print(f"status=502 latency_ms={elapsed_ms} error={exc}")
        return _response(502, {"error": f"Failed to reach EC2: {exc}", "proxy_latency_ms": elapsed_ms})

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    # CloudWatch Logs captures stdout from the function.
    print(f"status={status} latency_ms={elapsed_ms} target={target}")

    try:
        combined = json.loads(raw)
        if not isinstance(combined, dict):
            combined = {"result": combined}
    except json.JSONDecodeError:
        combined = {"upstream_body": raw}
    combined["proxy_latency_ms"] = elapsed_ms
    return _response(status, combined)
