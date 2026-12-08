import os

from dotenv import load_dotenv

# Reads .env if present. Real environment variables take priority over .env values.
load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/champion/model.joblib")
METADATA_PATH = os.getenv("METADATA_PATH", "artifacts/champion/metrics.json")
BATCH_STATS_PATH = os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json")
PREDICTION_LOG_PATH = os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local")  # "local" or "sagemaker"
SAGEMAKER_ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "")
AWS_REGION = os.getenv("AWS_REGION", "")