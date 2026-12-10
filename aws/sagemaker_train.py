"""SageMaker training and inference script for the PropVal champion model.

Training (SageMaker runs this file as the entry point):
    python sagemaker_train.py --train <dir> --validation <dir> --model-dir <dir>

Inference (SageMaker imports this file and calls model_fn, input_fn, predict_fn, output_fn).
"""

import argparse
import glob
import json
import os
from io import StringIO

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"
MODEL_FILE = "model.joblib"


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def build_pipeline(random_state: int = 42) -> Pipeline:
    """Same pipeline and hyperparameters as the champion promoted by Airflow."""
    return Pipeline(
        steps=[
            ("preprocessor", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])),
            ("model", HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.06,
                max_depth=10,
                max_leaf_nodes=48,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=random_state,
            )),
        ]
    )


def _read_channel(directory: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _check_columns(df: pd.DataFrame, where: str) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{where} data is missing columns: {missing}")
    if df[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError(f"{where} data contains null values")


def train(args: argparse.Namespace) -> None:
    train_df = _read_channel(args.train)
    _check_columns(train_df, "training")
    print(f"Training rows: {len(train_df)}")

    pipeline = build_pipeline(args.random_state)
    pipeline.fit(train_df[FEATURES], train_df[TARGET])

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(args.model_dir, MODEL_FILE))

    # Optional held-out evaluation, so the metrics land in the training job logs
    if args.validation and os.path.isdir(args.validation):
        val_df = _read_channel(args.validation)
        _check_columns(val_df, "validation")
        preds = pipeline.predict(val_df[FEATURES])
        metrics = {
            "rmse": round(float(np.sqrt(mean_squared_error(val_df[TARGET], preds))), 4),
            "mae": round(float(mean_absolute_error(val_df[TARGET], preds)), 4),
            "r2": round(float(r2_score(val_df[TARGET], preds)), 4),
            "eval_rows": int(len(val_df)),
        }
        # SageMaker parses lines like this from the logs
        print(f"validation_rmse={metrics['rmse']};")
        print(f"validation_mae={metrics['mae']};")
        print(f"validation_r2={metrics['r2']};")
        with open(os.path.join(args.model_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

    print(f"Model saved to {os.path.join(args.model_dir, MODEL_FILE)}")


# ---------------------------------------------------------------------
# Inference functions called by the SageMaker scikit-learn container
# ---------------------------------------------------------------------
def model_fn(model_dir: str):
    """Load the model from the unpacked model.tar.gz."""
    return joblib.load(os.path.join(model_dir, MODEL_FILE))


def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    """Parse the request into a DataFrame with the 8 features in the right order."""
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")

    content_type = (request_content_type or "").split(";")[0].strip().lower()

    if content_type == "application/json":
        payload = json.loads(request_body)
        if isinstance(payload, dict) and "records" in payload:
            records = payload["records"]
        elif isinstance(payload, dict):
            records = [payload]
        else:
            records = payload
        frame = pd.DataFrame(records)
        missing = [c for c in FEATURES if c not in frame.columns]
        if missing:
            raise ValueError(f"Request is missing required features: {missing}")
        return frame[FEATURES].astype(float)

    if content_type == "text/csv":
        # Rows of 8 comma-separated values, no header, in FEATURES order
        frame = pd.read_csv(StringIO(request_body), header=None)
        if frame.shape[1] != len(FEATURES):
            raise ValueError(f"CSV rows must have {len(FEATURES)} values, got {frame.shape[1]}")
        frame.columns = FEATURES
        return frame.astype(float)

    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data: pd.DataFrame, model) -> np.ndarray:
    return model.predict(input_data)


def output_fn(prediction, accept: str) -> str:
    """Return the predictions as JSON."""
    accept_type = (accept or "application/json").split(",")[0].split(";")[0].strip().lower()
    if accept_type not in ("application/json", "*/*", ""):
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps({"predictions": [round(float(p), 4) for p in prediction]})


# ---------------------------------------------------------------------
# Entry point for SageMaker training jobs (and for local testing)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION", ""))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    train(parser.parse_known_args()[0])