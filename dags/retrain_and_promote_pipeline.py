from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task, TriggerRule  # TriggerRule used later in the join task

# Inside the Astro container the project root is /usr/local/airflow
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TMP_DIR = ARTIFACTS_DIR / "tmp"


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Daily retraining with champion-challenger promotion for PropVal.",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "owner": "qamar",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "retraining"],
)
def retrain_and_promote_pipeline():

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

    ingested = ingest_and_merge()
    validated = validate_and_persist(ingested)


retrain_and_promote_pipeline()