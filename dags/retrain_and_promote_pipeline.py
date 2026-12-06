"""DAG 1: daily retrain, evaluate, and champion-challenger promotion."""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import dag


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2},
    tags=["propval", "training"],
)
def retrain_and_promote_pipeline():
    """Merge data, train candidates, and promote only when the gate passes."""


retrain_and_promote_pipeline()
