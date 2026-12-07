import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.sdk import dag, task, get_current_context

# Inside the Astro container the project root is /usr/local/airflow
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
TMP_DIR = ARTIFACTS_DIR / "tmp"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"

MODEL_PATH = CHAMPION_DIR / "model.joblib"
METADATA_PATH = CHAMPION_DIR / "metrics.json"
INCOMING_PATH = DATA_DIR / "incoming_scoring.csv"
BATCH_STATS_PATH = ARTIFACTS_DIR / "batch_stats.json"

REQUIRED_METADATA_KEYS = ["model_version", "model_family", "feature_names", "rmse", "mae", "r2"]

# Extreme-prediction thresholds (from the assignment)
EXTREME_LOW = 0.5
EXTREME_HIGH = 5.0


def _safe_run_id(run_id: str) -> str:
    """Make an Airflow run_id safe for filenames (':' and '+' are invalid on Windows)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)


@dag(
    dag_id="batch_scoring_pipeline",
    description="Scheduled batch inference and monitoring summary for PropVal.",
    schedule="0 */6 * * *",            # cron: minute 0 of every 6th hour (00:00, 06:00, 12:00, 18:00 UTC)
    start_date=datetime(2026, 1, 1),   # fixed start_date
    catchup=False,                     # don't backfill missed intervals
    default_args={
        "owner": "qamar",
        "retries": 2,                  # each task retries twice on failure
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "batch-scoring"],
)
def batch_scoring_pipeline():

    # ---------------------------------------------------------------
    # Pre-Flight Guard Task
    # ---------------------------------------------------------------
    @task
    def check_inputs_and_model() -> dict:
        """Confirm the champion artifacts and the incoming CSV exist and pass schema checks."""
        import pandas as pd
        from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe

        # 1. Existence and non-empty files
        for path in (MODEL_PATH, METADATA_PATH, INCOMING_PATH):
            if not path.exists():
                raise FileNotFoundError(f"Pre-flight check failed: missing file {path}")
            if path.stat().st_size == 0:
                raise ValueError(f"Pre-flight check failed: file is empty {path}")

        # 2. Champion metadata schema
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in metadata]
        if missing_keys:
            raise ValueError(f"Pre-flight check failed: metrics.json is missing keys {missing_keys}")
        if list(metadata["feature_names"]) != FEATURE_COLUMNS:
            raise ValueError(
                "Pre-flight check failed: champion feature_names do not match the expected "
                f"features. Got {metadata['feature_names']}"
            )

        # 3. Incoming scoring data schema: 8 features, no nulls, numeric, valid ranges
        incoming = pd.read_csv(INCOMING_PATH)
        validate_dataframe(incoming, require_target=False)
        if TARGET_COLUMN in incoming.columns:
            raise ValueError(
                f"Pre-flight check failed: incoming data must be unlabeled but contains '{TARGET_COLUMN}'"
            )

        summary = {
            "model_path": str(MODEL_PATH),
            "incoming_path": str(INCOMING_PATH),
            "model_version": metadata["model_version"],
            "model_family": metadata["model_family"],
            "incoming_rows": int(len(incoming)),
        }
        print(f"Pre-flight checks passed: {summary}")
        return summary  # lightweight XCom: paths, version and row count only

    # ---------------------------------------------------------------
    # Batch Inference
    # ---------------------------------------------------------------
    @task
    def run_batch_inference(preflight: dict) -> dict:
        """Load the active champion and predict every row in incoming_scoring.csv."""
        import time

        import joblib
        import numpy as np
        import pandas as pd
        from include.ml.preprocess import FEATURE_COLUMNS

        run_id = _safe_run_id(get_current_context()["run_id"])

        model = joblib.load(preflight["model_path"])
        incoming = pd.read_csv(preflight["incoming_path"])
        X = incoming[FEATURE_COLUMNS]

        start = time.perf_counter()
        predictions = model.predict(X)
        inference_seconds = round(time.perf_counter() - start, 4)

        # Sanity checks on the output
        if len(predictions) != len(incoming):
            raise ValueError(
                f"Prediction count {len(predictions)} does not match input rows {len(incoming)}"
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Batch inference produced NaN or infinite predictions")

        # Persist predictions to a temporary file; only the path goes through XCom
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        raw_path = TMP_DIR / f"batch_predictions_raw_{run_id}.csv"
        pd.DataFrame(
            {"row_id": np.arange(len(predictions)), "predicted_median_value": predictions}
        ).to_csv(raw_path, index=False)

        summary = {
            "predictions_path": str(raw_path),
            "run_id": run_id,
            "model_version": preflight["model_version"],
            "model_family": preflight["model_family"],
            "record_count": int(len(predictions)),
            "inference_seconds": inference_seconds,
        }
        print(f"Batch inference complete: {summary}")
        return summary  # lightweight XCom: path and counts, never the predictions themselves

    # ---------------------------------------------------------------
    # Parallel Post-Processing (fan-out)
    # ---------------------------------------------------------------
    @task
    def save_batch_predictions(inference: dict) -> dict:
        """Write timestamped predictions to artifacts/predictions/batch_<run_id>.csv."""
        import pandas as pd

        raw = pd.read_csv(inference["predictions_path"])
        features = pd.read_csv(INCOMING_PATH)

        if len(raw) != len(features):
            raise ValueError(
                f"Row mismatch: {len(raw)} predictions vs {len(features)} incoming rows"
            )

        out = pd.concat([features.reset_index(drop=True), raw["predicted_median_value"]], axis=1)
        out["model_version"] = inference["model_version"]
        out["predicted_at"] = datetime.now(timezone.utc).isoformat()

        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PREDICTIONS_DIR / f"batch_{inference['run_id']}.csv"
        out.to_csv(out_path, index=False)

        summary = {"predictions_file": str(out_path), "rows": int(len(out))}
        print(f"Saved batch predictions: {summary}")
        return summary

    @task
    def compute_monitoring_stats(inference: dict) -> dict:
        """Compute monitoring statistics and write artifacts/batch_stats.json."""
        import pandas as pd

        preds = pd.read_csv(inference["predictions_path"])["predicted_median_value"]

        stats = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": int(((preds < EXTREME_LOW) | (preds > EXTREME_HIGH)).sum()),
            "model_version": inference["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        # Write through a temp file, then replace, so the API never reads a partial file
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = BATCH_STATS_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        os.replace(tmp_path, BATCH_STATS_PATH)

        print(f"Monitoring stats written to {BATCH_STATS_PATH}: {stats}")
        return stats

    # ---------------------------------------------------------------
    # Task wiring
    # ---------------------------------------------------------------
    preflight = check_inputs_and_model()
    inference = run_batch_inference(preflight)

    # Both tasks depend only on `inference`, so Airflow runs them in parallel
    save_batch_predictions(inference)
    compute_monitoring_stats(inference)


batch_scoring_pipeline()