from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task, TriggerRule  # TriggerRule is used later in the join task

# Inside the Astro container the project root is /usr/local/airflow
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TMP_DIR = ARTIFACTS_DIR / "tmp"


def _train_candidate(model_name: str, model_family: str, validated: dict, out_file: str) -> dict:
    """Train one full Pipeline on the validated table and save it as a temporary artifact."""
    import time

    import joblib
    import pandas as pd
    from include.ml.preprocess import split_features_target
    from include.ml.train import build_model_pipeline

    df = pd.read_csv(validated["validated_path"])
    X_train, y_train = split_features_target(df)

    pipeline = build_model_pipeline(model_name=model_name, random_state=42)

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = round(time.perf_counter() - start, 2)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    model_path = TMP_DIR / out_file
    joblib.dump(pipeline, model_path)

    summary = {
        "model_name": model_name,
        "model_family": model_family,
        "model_path": str(model_path),
        "train_rows": int(len(X_train)),
        "train_seconds": train_seconds,
    }
    print(f"Trained candidate: {summary}")
    return summary  # lightweight XCom: path and metadata only, never the model object


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Daily retraining with champion-challenger promotion for PropVal.",
    schedule="@daily",                 # runs once per day
    start_date=datetime(2026, 1, 1),   # fixed start_date (no datetime.now())
    catchup=False,                     # don't backfill missed intervals
    default_args={
        "owner": "qamar",
        "retries": 2,                  # each task retries twice on failure
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "retraining"],
)
def retrain_and_promote_pipeline():

    # ---------------------------------------------------------------
    # Data Ingestion and Validation
    # ---------------------------------------------------------------
    @task
    def ingest_and_merge() -> dict:
        """Merge baseline_train.csv with new_batch.csv and save the raw merged table."""
        import pandas as pd

        baseline = pd.read_csv(DATA_DIR / "baseline_train.csv")
        new_batch = pd.read_csv(DATA_DIR / "new_batch.csv")
        combined = pd.concat([baseline, new_batch], ignore_index=True)

        TMP_DIR.mkdir(parents=True, exist_ok=True)
        raw_path = TMP_DIR / "combined_train_raw.csv"
        combined.to_csv(raw_path, index=False)

        summary = {
            "raw_path": str(raw_path),
            "baseline_rows": int(len(baseline)),
            "new_batch_rows": int(len(new_batch)),
            "combined_rows": int(len(combined)),
        }
        print(f"Ingestion summary: {summary}")
        return summary  # lightweight XCom: paths and counts only

    @task
    def validate_and_persist(ingest_summary: dict) -> dict:
        """Validate schema, nulls, dtypes and domain ranges, then persist the training table."""
        import pandas as pd
        from include.ml.preprocess import (
            FEATURE_COLUMNS,
            TARGET_COLUMN,
            validate_dataframe,
        )

        df = pd.read_csv(ingest_summary["raw_path"])
        validate_dataframe(df, require_target=True)  # raises ValueError -> task fails and retries

        validated_path = TMP_DIR / "validated_train.csv"
        df.to_csv(validated_path, index=False)

        summary = {
            "validated_path": str(validated_path),
            "rows": int(len(df)),
            "columns_checked": FEATURE_COLUMNS + [TARGET_COLUMN],
            "null_count": int(df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum().sum()),
        }
        print(f"Validation passed: {summary}")
        return summary

    # ---------------------------------------------------------------
    # Parallel Candidate Training
    # ---------------------------------------------------------------
    @task
    def train_model_a(validated: dict) -> dict:
        """Model A: RandomForestRegressor."""
        return _train_candidate(
            model_name="random_forest",
            model_family="RandomForestRegressor",
            validated=validated,
            out_file="model_a_random_forest.joblib",
        )

    @task
    def train_model_b(validated: dict) -> dict:
        """Model B: HistGradientBoostingRegressor."""
        return _train_candidate(
            model_name="hist_gb",
            model_family="HistGradientBoostingRegressor",
            validated=validated,
            out_file="model_b_hist_gb.joblib",
        )

    # ---------------------------------------------------------------
    # Task wiring
    # ---------------------------------------------------------------
    ingested = ingest_and_merge()
    validated = validate_and_persist(ingested)

    # Both candidates depend only on `validated`, so Airflow runs them in parallel
    model_a = train_model_a(validated)
    model_b = train_model_b(validated)


retrain_and_promote_pipeline()