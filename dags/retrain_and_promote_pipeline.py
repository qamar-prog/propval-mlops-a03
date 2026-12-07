import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.sdk import dag, task, TriggerRule, get_current_context

# Inside the Astro container the project root is /usr/local/airflow
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TMP_DIR = ARTIFACTS_DIR / "tmp"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"

# Promotion gate (from the assignment)
MIN_R2 = 0.78
MIN_DELTA_R2 = 0.005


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


def _evaluate_candidate(train_summary: dict) -> dict:
    """Score a trained candidate on eval_holdout.csv and return a lightweight summary."""
    from include.ml.evaluate import evaluate_model

    metadata = evaluate_model(
        model_path=train_summary["model_path"],
        eval_path=DATA_DIR / "eval_holdout.csv",
        metrics_path=None,                      # temporary candidate: don't write metrics.json
        model_version="candidate",
        model_family=train_summary["model_family"],
        random_state=42,
    )

    summary = {
        "model_name": train_summary["model_name"],
        "model_family": train_summary["model_family"],
        "model_path": train_summary["model_path"],   # temporary artifact path, not the model
        "eval_rows": metadata["eval_rows"],
        "rmse": metadata["rmse"],
        "mae": metadata["mae"],
        "r2": metadata["r2"],
    }
    print(f"Evaluation summary: {summary}")
    return summary  # lightweight XCom: three metrics plus a path


def _load_champion_metadata() -> dict:
    return json.loads((CHAMPION_DIR / "metrics.json").read_text(encoding="utf-8"))


def _promotion_decision(best: dict, champion: dict) -> tuple[bool, float, str]:
    """Apply the promotion gate. Returns (promote, delta_r2, human-readable reason)."""
    best_r2 = float(best["r2"])
    champion_r2 = float(champion["r2"])
    delta = round(best_r2 - champion_r2, 6)

    if best_r2 < MIN_R2:
        return False, delta, (
            f"best challenger R2 {best_r2:.4f} is below the absolute threshold {MIN_R2}"
        )
    if delta < MIN_DELTA_R2:
        return False, delta, (
            f"improvement over champion is {delta:.4f}, below the required delta R2 {MIN_DELTA_R2}"
        )
    return True, delta, (
        f"best challenger R2 {best_r2:.4f} >= {MIN_R2} and improves on champion by {delta:.4f} "
        f"(>= {MIN_DELTA_R2})"
    )


def _bump_major(version: str) -> str:
    """1.0.0 -> 2.0.0"""
    major = int(version.split(".")[0])
    return f"{major + 1}.0.0"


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
    # Evaluation and XCom Metadata Passing
    # ---------------------------------------------------------------
    @task
    def evaluate_model_a(train_summary: dict) -> dict:
        """Evaluate Model A on eval_holdout.csv."""
        return _evaluate_candidate(train_summary)

    @task
    def evaluate_model_b(train_summary: dict) -> dict:
        """Evaluate Model B on eval_holdout.csv."""
        return _evaluate_candidate(train_summary)

    # ---------------------------------------------------------------
    # Champion-vs-Challenger Branching
    # ---------------------------------------------------------------
    @task
    def select_best_challenger(eval_a: dict, eval_b: dict) -> dict:
        """Pick the candidate with the higher held-out R2."""
        best = eval_a if eval_a["r2"] >= eval_b["r2"] else eval_b
        print(
            f"Model A R2={eval_a['r2']:.4f} | Model B R2={eval_b['r2']:.4f} "
            f"-> best challenger: {best['model_family']}"
        )
        return best

    @task.branch
    def decide_promotion(best: dict) -> str:
        """Return the task_id of the branch to follow."""
        champion = _load_champion_metadata()
        promote, delta, reason = _promotion_decision(best, champion)
        print(
            f"Champion v{champion['model_version']} R2={champion['r2']:.4f} | "
            f"best challenger {best['model_family']} R2={best['r2']:.4f} | "
            f"delta R2={delta:.4f}"
        )
        print(f"Decision: {'promote_challenger' if promote else 'keep_current_champion'} ({reason})")
        return "promote_challenger" if promote else "keep_current_champion"

    @task
    def promote_challenger(best: dict) -> dict:
        """Archive the current champion, then install the winner as the new champion."""
        old_meta = _load_champion_metadata()
        old_version = old_meta["model_version"]
        new_version = _bump_major(old_version)

        # 1. Archive the existing champion
        archive_dir = ARCHIVE_DIR / f"v{old_version}"
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CHAMPION_DIR / "model.joblib", archive_dir / "model.joblib")
        shutil.copy2(CHAMPION_DIR / "metrics.json", archive_dir / "metrics.json")

        # 2. Copy the winning model into place (copy to a temp name, then atomic replace,
        #    so the FastAPI reload never sees a half-written file)
        tmp_model = CHAMPION_DIR / "model.joblib.tmp"
        shutil.copy2(best["model_path"], tmp_model)
        os.replace(tmp_model, CHAMPION_DIR / "model.joblib")

        # 3. Write updated metadata with the incremented version
        from include.ml.preprocess import FEATURE_COLUMNS

        now = datetime.now(timezone.utc).isoformat()
        new_meta = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "r2": best["r2"],
            "random_state": 42,
            "trained_at": now,
            "promoted_at": now,
            "previous_version": old_version,
        }
        tmp_meta = CHAMPION_DIR / "metrics.json.tmp"
        tmp_meta.write_text(json.dumps(new_meta, indent=2), encoding="utf-8")
        os.replace(tmp_meta, CHAMPION_DIR / "metrics.json")

        summary = {
            "decision": "promoted",
            "old_version": old_version,
            "new_version": new_version,
            "model_family": best["model_family"],
            "r2": best["r2"],
            "archive_path": str(archive_dir),
        }
        print(f"Promotion complete: {summary}")
        return summary

    @task
    def keep_current_champion(best: dict) -> dict:
        """Log why the champion stays. artifacts/champion/ is not modified."""
        champion = _load_champion_metadata()
        _, delta, reason = _promotion_decision(best, champion)

        summary = {
            "decision": "kept",
            "champion_version": champion["model_version"],
            "champion_r2": champion["r2"],
            "best_challenger": best["model_family"],
            "best_challenger_r2": best["r2"],
            "delta_r2": delta,
            "reason": reason,
        }
        print(f"Keeping champion v{champion['model_version']}: {reason}")
        print(f"Comparison: {summary}")
        return summary

    # ---------------------------------------------------------------
    # Join Task
    # ---------------------------------------------------------------
    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(best: dict) -> dict:
        """Runs after whichever branch executed; the other branch is skipped, not failed."""
        ti = get_current_context()["ti"]
        # The branch that was skipped has no XCom, so xcom_pull returns None for it
        promoted = ti.xcom_pull(task_ids="promote_challenger")
        kept = ti.xcom_pull(task_ids="keep_current_champion")

        branch_taken = "promote_challenger" if promoted else "keep_current_champion"
        outcome = promoted or kept or {}

        champion = _load_champion_metadata()
        summary = {
            "branch_taken": branch_taken,
            "best_challenger": best["model_family"],
            "best_challenger_r2": best["r2"],
            "active_champion_version": champion["model_version"],
            "active_champion_family": champion["model_family"],
            "active_champion_r2": champion["r2"],
            "outcome": outcome,
        }
        print("=" * 60)
        print("PIPELINE SUMMARY")
        print(f"  Branch taken        : {branch_taken}")
        print(f"  Best challenger     : {best['model_family']} (R2={best['r2']:.4f})")
        print(
            f"  Active champion     : v{champion['model_version']} "
            f"{champion['model_family']} (R2={champion['r2']:.4f})"
        )
        print(f"  Outcome             : {outcome}")
        print("=" * 60)
        return summary

    # ---------------------------------------------------------------
    # Task wiring
    # ---------------------------------------------------------------
    ingested = ingest_and_merge()
    validated = validate_and_persist(ingested)

    # Both candidates depend only on `validated`, so Airflow runs them in parallel
    model_a = train_model_a(validated)
    model_b = train_model_b(validated)

    # Each evaluation consumes its trainer's XCom (path and metadata only)
    eval_a = evaluate_model_a(model_a)
    eval_b = evaluate_model_b(model_b)

    best = select_best_challenger(eval_a, eval_b)
    decision = decide_promotion(best)

    promote = promote_challenger(best)
    keep = keep_current_champion(best)

    # The branch task decides which of these two runs; the other is skipped
    decision >> [promote, keep]

    # Join: runs whichever branch was taken
    summary = log_pipeline_summary(best)
    [promote, keep] >> summary


retrain_and_promote_pipeline()