"""Automated verification client for the PropVal FastAPI service.

Usage:
    python client/test_client.py
    python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
"""

import argparse
import sys
import time

import httpx

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

# First three rows of the California Housing dataset
VALID_RECORDS = [
    {
        "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984126984126984,
        "AveBedrms": 1.0238095238095237, "Population": 322.0,
        "AveOccup": 2.5555555555555554, "Latitude": 37.88, "Longitude": -122.23,
    },
    {
        "MedInc": 8.3014, "HouseAge": 21.0, "AveRooms": 6.238137082601054,
        "AveBedrms": 0.9718804920913884, "Population": 2401.0,
        "AveOccup": 2.109841827768014, "Latitude": 37.86, "Longitude": -122.22,
    },
    {
        "MedInc": 7.2574, "HouseAge": 52.0, "AveRooms": 8.288135593220339,
        "AveBedrms": 1.0734463276836158, "Population": 496.0,
        "AveOccup": 2.8022598870056497, "Latitude": 37.85, "Longitude": -122.24,
    },
]
INVALID_RECORD = {**VALID_RECORDS[0], "MedInc": -1.0}  # MedInc must be > 0


# ---------------------------------------------------------------------
# Response validators: raise AssertionError with a short reason
# ---------------------------------------------------------------------
def check_health(data):
    assert data.get("status") == "ok", f"status is {data.get('status')!r}"
    assert data.get("model_loaded") is True, "model_loaded is not true"
    assert data.get("model_version"), "model_version is missing"


def check_model_info(data):
    for key in ("model_version", "model_family", "feature_names", "rmse", "mae", "r2"):
        assert key in data, f"missing key {key!r}"
    assert data["feature_names"] == FEATURES, "feature_names do not match the 8 expected features"
    assert 0 < data["r2"] <= 1, f"r2 {data['r2']} is outside (0, 1]"


def check_predict(data):
    for key in ("predicted_median_value", "model_version", "latency_ms", "inference_source"):
        assert key in data, f"missing key {key!r}"
    assert isinstance(data["predicted_median_value"], (int, float)), "prediction is not numeric"
    assert 0 < data["predicted_median_value"] < 10, f"implausible value {data['predicted_median_value']}"
    assert data["inference_source"] in ("local", "sagemaker"), f"unexpected source {data['inference_source']!r}"


def check_invalid(data):
    detail = data.get("detail")
    assert isinstance(detail, list) and detail, "422 body has no detail list"
    assert any("MedInc" in str(item.get("loc", "")) for item in detail), "422 detail does not mention MedInc"


def check_batch(data):
    assert len(data["predictions"]) == len(VALID_RECORDS), "prediction count does not match record count"
    summary = data["summary"]
    assert summary["count"] == len(VALID_RECORDS), f"summary.count is {summary['count']}"
    assert summary["min"] <= summary["mean"] <= summary["max"], "summary min/mean/max are inconsistent"


def check_stats(data):
    for key in ("total_predictions_served", "mean_latency_ms", "batch_summary"):
        assert key in data, f"missing key {key!r}"
    assert data["total_predictions_served"] >= 0, "negative prediction count"


def check_reload(data):
    assert data.get("status") == "reloaded", f"status is {data.get('status')!r}"
    assert data.get("previous_version") and data.get("new_version"), "versions missing"


# ---------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------
def run_check(client, results, label, method, path, expected, validate, body=None):
    status, latency, note, passed = None, None, "", False
    try:
        start = time.perf_counter()
        response = client.request(method, path, json=body)
        latency = round((time.perf_counter() - start) * 1000, 2)
        status = response.status_code
        if status != expected:
            note = f"expected {expected}: {response.text[:100]}"
        else:
            validate(response.json())
            passed = True
    except AssertionError as exc:
        note = f"assertion failed: {exc}"
    except httpx.HTTPError as exc:
        note = f"request error: {exc.__class__.__name__}"
    except ValueError:
        note = "response is not valid JSON"
    results.append((label, method, path, expected, status, latency, passed, note))


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated checks for the PropVal API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    results = []
    with httpx.Client(base_url=base_url, timeout=args.timeout) as client:
        run_check(client, results, "Health", "GET", "/health", 200, check_health)
        run_check(client, results, "Model info", "GET", "/model/info", 200, check_model_info)
        for i, record in enumerate(VALID_RECORDS, start=1):
            run_check(client, results, f"Predict (valid #{i})", "POST", "/predict", 200, check_predict, record)
        run_check(client, results, "Predict (invalid MedInc)", "POST", "/predict", 422, check_invalid, INVALID_RECORD)
        run_check(client, results, "Batch (3 records)", "POST", "/predict/batch", 200, check_batch, {"records": VALID_RECORDS})
        run_check(client, results, "Stats", "GET", "/stats", 200, check_stats)
        run_check(client, results, "Model reload", "POST", "/model/reload", 200, check_reload)

    print(f"\nPropVal API verification against {base_url}\n")
    print(f"{'Check':<26}{'Method':<7}{'Endpoint':<16}{'Expect':<8}{'Actual':<8}{'Latency(ms)':<13}Result")
    print("-" * 90)
    for label, method, path, expected, status, latency, passed, note in results:
        latency_text = f"{latency:.2f}" if latency is not None else "-"
        status_text = str(status) if status is not None else "-"
        verdict = "PASS" if passed else "FAIL"
        print(f"{label:<26}{method:<7}{path:<16}{expected:<8}{status_text:<8}{latency_text:<13}{verdict}")
        if note:
            print(f"    -> {note}")

    passed_count = sum(1 for r in results if r[6])
    print("-" * 90)
    print(f"{passed_count}/{len(results)} checks passed")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())