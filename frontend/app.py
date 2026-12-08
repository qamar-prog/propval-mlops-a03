import os
import time

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 10.0

st.set_page_config(page_title="PropVal Valuation", page_icon="🏠", layout="centered")


# ---------------------------------------------------------------------
# HTTP helpers: the frontend only ever talks to FastAPI over HTTP
# ---------------------------------------------------------------------
def call_api(method: str, path: str, payload: dict | None = None):
    """Return (response, error_message). Exactly one of them is None."""
    try:
        response = httpx.request(method, f"{API_BASE_URL}{path}", json=payload, timeout=TIMEOUT_SECONDS)
        return response, None
    except httpx.RequestError as exc:
        return None, f"Cannot reach the API at {API_BASE_URL} ({exc.__class__.__name__}). Is FastAPI running?"


def validation_messages(response: httpx.Response) -> list[str]:
    """Turn FastAPI's 422 body into short 'field: message' lines."""
    try:
        details = response.json().get("detail", [])
    except ValueError:
        return [response.text[:300]]
    lines = []
    for item in details:
        field = item["loc"][-1] if item.get("loc") else "request"
        lines.append(f"{field}: {item.get('msg', 'invalid value')}")
    return lines or ["Invalid input."]


# ---------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------
st.title("PropVal Valuation")
st.caption(f"California housing median value estimator. API: {API_BASE_URL}")

# ---------------------------------------------------------------------
# Inputs. No min/max here on purpose, so invalid values can reach the API
# and demonstrate its HTTP 422 handling.
# ---------------------------------------------------------------------
st.subheader("Property features")
left, right = st.columns(2)
with left:
    med_inc = st.number_input("MedInc (median income, $10k)", value=8.3252, step=0.1, format="%.4f")
    house_age = st.number_input("HouseAge (years)", value=41.0, step=1.0, format="%.1f")
    ave_rooms = st.number_input("AveRooms", value=6.9841, step=0.1, format="%.4f")
    ave_bedrms = st.number_input("AveBedrms", value=1.0238, step=0.01, format="%.4f")
with right:
    population = st.number_input("Population", value=322.0, step=10.0, format="%.1f")
    ave_occup = st.number_input("AveOccup", value=2.5556, step=0.1, format="%.4f")
    latitude = st.number_input("Latitude", value=37.88, step=0.01, format="%.4f")
    longitude = st.number_input("Longitude", value=-122.23, step=0.01, format="%.4f")

payload = {
    "MedInc": med_inc,
    "HouseAge": house_age,
    "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms,
    "Population": population,
    "AveOccup": ave_occup,
    "Latitude": latitude,
    "Longitude": longitude,
}

# ---------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------
just_predicted = False
if st.button("Predict", type="primary"):
    response, error = call_api("POST", "/predict", payload)
    if error:
        st.error(error)
    elif response.status_code == 200:
        data = response.json()
        just_predicted = True
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted median value", f"${data['predicted_median_value'] * 100_000:,.0f}")
        c2.metric("Model version", data["model_version"])
        c3.metric("Latency", f"{data['latency_ms']} ms")
        st.caption(
            f"Raw output: {data['predicted_median_value']} (hundreds of thousands of USD). "
            f"Inference source: {data['inference_source']}."
        )
    elif response.status_code == 422:
        st.error("The API rejected this input (HTTP 422). Please fix the following:")
        for line in validation_messages(response):
            st.write(f"- {line}")
    else:
        st.error(f"Unexpected response from the API (HTTP {response.status_code}): {response.text[:300]}")

# ---------------------------------------------------------------------
# Reload champion
# ---------------------------------------------------------------------
st.subheader("Champion model")
if st.button("Reload Champion Model"):
    response, error = call_api("POST", "/model/reload")
    if error:
        st.error(error)
    elif response.status_code == 200:
        data = response.json()
        st.success(
            f"Reload status: {data['status']}. "
            f"Previous version {data['previous_version']}, now serving {data['new_version']}."
        )
    else:
        st.error(f"Reload failed (HTTP {response.status_code}): {response.text[:300]}")

# ---------------------------------------------------------------------
# Model & Batch Stats Card (rendered last, so it reflects the actions above)
# ---------------------------------------------------------------------
st.divider()
st.subheader("Model & Batch Stats")
st.button("Refresh stats")  # any click reruns the script, which re-fetches everything below

if just_predicted:
    time.sleep(0.3)  # the audit-log write is a background task, so give it a moment to land

info_resp, info_err = call_api("GET", "/model/info")
stats_resp, stats_err = call_api("GET", "/stats")

if info_err or stats_err:
    st.error(info_err or stats_err)
else:
    if info_resp.status_code == 200:
        info = info_resp.json()
        st.markdown("**Active champion**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Version", info["model_version"])
        m2.metric("Family", info["model_family"])
        m3.metric("R²", f"{info['r2']:.4f}")
        m4, m5, m6 = st.columns(3)
        m4.metric("RMSE", f"{info['rmse']:.4f}")
        m5.metric("MAE", f"{info['mae']:.4f}")
        m6.metric("Promoted at", (info.get("promoted_at") or "n/a")[:19].replace("T", " "))
    else:
        st.error(f"/model/info returned HTTP {info_resp.status_code}")

    if stats_resp.status_code == 200:
        stats = stats_resp.json()
        st.markdown("**Live API serving stats (since API startup)**")
        s1, s2 = st.columns(2)
        s1.metric("Predictions served", stats["total_predictions_served"])
        s2.metric("Mean latency", f"{stats['mean_latency_ms']} ms")

        st.markdown("**Latest Airflow batch-scoring summary**")
        batch = stats.get("batch_summary")
        if batch:
            b1, b2, b3 = st.columns(3)
            b1.metric("Records scored", batch["record_count"])
            b2.metric("Mean prediction", batch["mean_prediction"])
            b3.metric("Extreme predictions", batch["extreme_prediction_count"])
            b4, b5, b6 = st.columns(3)
            b4.metric("Min prediction", batch["min_prediction"])
            b5.metric("Max prediction", batch["max_prediction"])
            b6.metric("Batch model", batch["model_version"])
            st.caption(f"Generated at {batch['generated_at']}")
        else:
            st.info("No batch summary yet. Run the batch_scoring_pipeline DAG in Airflow.")
    else:
        st.error(f"/stats returned HTTP {stats_resp.status_code}")