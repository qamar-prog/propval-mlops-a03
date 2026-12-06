from datetime import datetime, timedelta

from airflow.sdk import dag, task, TriggerRule  # TriggerRule is used in the join task later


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

    @task
    def placeholder():
        # Temporary task so the DAG imports cleanly.
        # We replace it with the real tasks heading by heading.
        print("DAG 1 skeleton loaded.")

    placeholder()


retrain_and_promote_pipeline()