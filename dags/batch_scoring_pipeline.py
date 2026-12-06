"""DAG 2: scheduled batch scoring and monitoring summary."""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import dag


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2},
    tags=["propval", "scoring"],
)
def batch_scoring_pipeline():
    """Score incoming_scoring.csv with the active champion model."""


batch_scoring_pipeline()
