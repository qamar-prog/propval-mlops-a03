import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task, get_current_context

# Inside the Astro container the project root is /usr/local/airflow
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
TMP_DIR = ARTIFACTS_DIR / "tmp"

MODEL_PATH = CHAMPION_DIR / "model.joblib"
METADATA_PATH = CHAMPION_DIR / "metrics.json"
INCOMING_PATH = DATA_DIR / "incoming_scoring.csv"

REQUIRED_METADATA_KEYS = ["model_version", "model_family", "feature_names", "rmse", "mae", "r2"]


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
    # Task wiring
    # ---------------------------------------------------------------
    preflight = check_inputs_and_model()
    inference = run_batch_inference(preflight)


batch_scoring_pipeline()