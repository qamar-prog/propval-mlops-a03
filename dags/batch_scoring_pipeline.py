from datetime import datetime, timedelta

from airflow.sdk import dag, task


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

    @task
    def placeholder():
        # Temporary task so the DAG imports cleanly.
        # We replace it heading by heading: guard, inference, fan-out post-processing.
        print("DAG 2 skeleton loaded.")

    placeholder()


batch_scoring_pipeline()