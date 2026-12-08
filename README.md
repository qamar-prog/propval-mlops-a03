# PropVal Analytics — MLOps Assignment 03

End-to-end MLOps pipeline for California housing valuation:

1. **Airflow (Astro)**: automated retraining with champion-challenger promotion, plus scheduled batch scoring
2. **FastAPI + Streamlit**: local serving of the promoted champion model
3. **AWS Free Tier**: SageMaker Serverless Inference, FastAPI on EC2, Lambda proxy

Dataset: `sklearn.datasets.fetch_california_housing` (20,640 rows, 8 features, target `MedHouseVal`).
All data splits and stochastic models use `random_state=42`.

## Repository layout

```
propval-mlops-a03/
├── dags/
│   ├── retrain_and_promote_pipeline.py   # DAG 1 (daily)
│   └── batch_scoring_pipeline.py         # DAG 2 (every 6 hours)
├── include/
│   ├── __init__.py
│   └── ml/
│       ├── __init__.py
│       ├── load_data.py
│       ├── preprocess.py
│       ├── train.py
│       └── evaluate.py
├── app/                  # FastAPI service            (Milestone 2)
├── frontend/             # Streamlit card             (Milestone 2)
├── client/               # automated test client      (Milestone 2)
├── aws/                  # SageMaker + Lambda scripts (Milestone 3)
├── data/                 # generated CSVs (not committed)
├── artifacts/            # models and metrics (not committed)
├── docker-compose.override.yml   # mounts data/ and artifacts/ into Airflow
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- Docker Desktop (WSL 2 backend on Windows) or Docker Engine on Linux
- [Astro CLI](https://www.astronomer.io/docs/astro/cli/install-cli)
- Git

## Clean-clone setup

```bash
git clone https://github.com/qamar-prog/propval-mlops-a03.git
cd propval-mlops-a03
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.venv\Scripts\activate
```
```bash
# Linux / macOS
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

Do not commit `.env`, CSV splits, `.pem` keys, AWS credentials, or `model.joblib` files. They are in `.gitignore`.

## Step 1: Prerequisite (starter kit and Champion v1.0)

Run from the repository root:

```bash
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
```

Expected split sizes: 12,384 baseline / 4,128 new batch / 2,064 eval holdout / 2,064 incoming scoring.

Champion v1.0 baseline (Ridge) on `eval_holdout.csv`:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Champion v1.0 (Ridge) | 0.7222 | 0.5281 | 0.6165 |

This creates `artifacts/champion/model.joblib` and `artifacts/champion/metrics.json`. The Airflow DAGs need them before they can run.

## Step 2: Airflow with Astro (Milestone 1)

Start the local Airflow stack (Docker Desktop must be running):

```bash
astro dev start
```

- Airflow UI: http://localhost:8080 (no login prompt in local Astro)
- `docker-compose.override.yml` mounts `data/` and `artifacts/` into the Airflow containers, so DAGs read and write the same files you see on your machine.

Check that there are no DAG import errors:

```bash
astro dev run dags list-import-errors
astro dev run dags list
```

Useful commands:

```bash
astro dev restart    # after changing requirements.txt or the compose override
astro dev stop       # stop the stack
astro dev bash       # shell inside the scheduler container
```

Note: the Astro runtime image uses Python 3.14, so dependency pins in `requirements.txt` are chosen to have prebuilt wheels for both Python 3.11+ (local) and 3.14 (Airflow).

### DAG 1: `retrain_and_promote_pipeline` (schedule `@daily`)

```bash
astro dev run dags unpause retrain_and_promote_pipeline
astro dev run dags trigger retrain_and_promote_pipeline
```

Task flow:

```
ingest_and_merge -> validate_and_persist
  -> train_model_a (RandomForest)      -> evaluate_model_a
  -> train_model_b (HistGradientBoost) -> evaluate_model_b
  -> select_best_challenger -> decide_promotion (@task.branch)
       -> promote_challenger | keep_current_champion
  -> log_pipeline_summary (TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
```

Promotion gate: the best challenger is promoted only if its held-out R² is at least 0.78 **and** it beats the current champion by at least 0.005. On promotion the old champion is archived to `artifacts/archive/v<old_version>/`, the winner is copied to `artifacts/champion/model.joblib`, and `metrics.json` is rewritten with the next major version (for example 2.0.0). Otherwise the champion is left untouched and the comparison is logged.

Observed results on the first run:

| Model | RMSE | MAE | R² | Decision |
|---|---|---|---|---|
| Champion v1.0 (Ridge) | 0.7222 | 0.5281 | 0.6165 | Baseline champion |
| HistGradientBoostingRegressor | 0.4377 | 0.2895 | 0.8591 | Promoted to v2.0.0 |

Running the DAG again with v2.0.0 as champion takes the `keep_current_champion` branch.

To repeat the promotion from a clean state, delete `artifacts/champion/` and `artifacts/archive/`, then re-run the Step 1 commands.

### DAG 2: `batch_scoring_pipeline` (schedule `0 */6 * * *`)

```bash
astro dev run dags unpause batch_scoring_pipeline
astro dev run dags trigger batch_scoring_pipeline
```

Task flow:

```
check_inputs_and_model -> run_batch_inference
  -> save_batch_predictions   (artifacts/predictions/batch_<run_id>.csv)
  -> compute_monitoring_stats (artifacts/batch_stats.json)
```

- `check_inputs_and_model` is a pre-flight guard. It fails the run if `artifacts/champion/model.joblib`, `artifacts/champion/metrics.json` or `data/incoming_scoring.csv` is missing, empty or fails schema checks.
- `run_batch_inference` scores every row of `data/incoming_scoring.csv` with the active champion.
- The two post-processing tasks run in parallel. `batch_stats.json` holds `record_count`, `mean_prediction`, `min_prediction`, `max_prediction`, `extreme_prediction_count` (predictions below 0.5 or above 5.0), `model_version` and `generated_at`.

Failure and retry demonstration:

```bash
# 1. Break the input
mv data/incoming_scoring.csv data/incoming_scoring.csv.bak     # PowerShell: Rename-Item
# 2. Trigger the DAG: check_inputs_and_model fails after 2 retries, downstream tasks are upstream_failed
astro dev run dags trigger batch_scoring_pipeline
# 3. Restore the input and trigger a clean recovery run
mv data/incoming_scoring.csv.bak data/incoming_scoring.csv
astro dev run dags trigger batch_scoring_pipeline
```

## Step 3: FastAPI service and frontend (Milestone 2)

**TODO**: environment setup (`cp .env.example .env`), `uvicorn app.main:app --host 0.0.0.0 --port 8000`, `streamlit run frontend/app.py --server.port 8501`, and `python client/test_client.py`.

## Step 4: Docker image (Milestone 2)

## Step 3: FastAPI service and Streamlit frontend (Milestone 2)

Install the local dependencies (`requirements-api.txt` includes `requirements.txt`):

```bash
python -m pip install -r requirements-api.txt -r requirements-frontend.txt
cp .env.example .env          # PowerShell: Copy-Item .env.example .env
```

The champion artifacts in `artifacts/champion/` must exist before the API starts (from Step 1 or an Airflow promotion). If they are missing, the API logs a clear error and exits.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `artifacts/champion/model.joblib` | Champion model artifact |
| `METADATA_PATH` | `artifacts/champion/metrics.json` | Champion metadata |
| `BATCH_STATS_PATH` | `artifacts/batch_stats.json` | Airflow batch summary |
| `PREDICTION_LOG_PATH` | `artifacts/prediction_log.jsonl` | JSONL audit log |
| `API_HOST`, `API_PORT` | `0.0.0.0`, `8000` | Server bind address |
| `INFERENCE_MODE` | `local` | `local` or `sagemaker` (Milestone 3) |
| `SAGEMAKER_ENDPOINT_NAME`, `AWS_REGION` | empty | Only needed when `INFERENCE_MODE=sagemaker` |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Used by the frontend to reach FastAPI |

### Run the API, frontend and test client

Terminal 1 (FastAPI, from the repository root):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Terminal 2 (frontend):

```bash
streamlit run frontend/app.py --server.port 8501
```

Terminal 3 (automated checks):

```bash
python client/test_client.py
python client/test_client.py --base-url http://127.0.0.1:8000
```

- Swagger UI: http://127.0.0.1:8000/docs (open `127.0.0.1`, not `0.0.0.0`, in the browser)
- Frontend: http://localhost:8501

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Status, `model_loaded`, active `model_version` |
| `/predict` | POST | One record with all 8 features, returns the valuation |
| `/predict/batch` | POST | `{"records": [...]}` with 1 to 50 records, returns predictions and summary statistics |
| `/model/info` | GET | Version, family, feature names, rmse/mae/r2, promotion timestamp |
| `/stats` | GET | Live serving metrics plus the latest Airflow batch summary |
| `/model/reload` | POST | Reloads the champion from disk without restarting the server |

Inputs are validated with Pydantic v2. Missing fields or out-of-range values return HTTP 422.

Sample payload generator:

```bash
python -c "from sklearn.datasets import fetch_california_housing; import json; d=fetch_california_housing(); print(json.dumps(dict(zip(d.feature_names, map(float, d.data[0])))))"
```

On Windows PowerShell, use `curl.exe` (not `curl`) and send JSON from a file:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@payload.json"
```

### Audit logging

Every `/predict` and `/predict/batch` call appends a JSON line to `artifacts/prediction_log.jsonl` through a FastAPI background task, after the response is sent. `/stats` derives the request counter and mean latency from this log.

### Live model reload

After Airflow promotes a new champion (or you replace the files in `artifacts/champion/`):

```bash
curl -X POST http://127.0.0.1:8000/model/reload
curl http://127.0.0.1:8000/model/info
```

The response shows the previous and new version, and the Uvicorn process is not restarted. If the new artifacts cannot be read, the server keeps serving the old model.

## Step 4: Docker image (Milestone 2)

The root `Dockerfile` has two stages. The `api` stage is the lean, non-root FastAPI image (`python:3.11-slim`, user `appuser`, champion artifacts baked in). The last stage is the Astro Runtime image, so `astro dev start` still builds Airflow. Always build the API with `--target api`.

The image copies `artifacts/champion/`, so run Step 1 or an Airflow promotion first. Stop any local Uvicorn first, because the container uses port 8000.

```bash
docker build --target api -t propval-api:1.0.0 .
docker run -d --name propval-api -p 8000:8000 propval-api:1.0.0
docker logs propval-api
```

Verify:

```bash
curl http://127.0.0.1:8000/health
python client/test_client.py --base-url http://127.0.0.1:8000
docker exec propval-api whoami        # appuser
```

Stop and remove the container when done:

```bash
docker stop propval-api && docker rm propval-api
```

Notes:
- `/stats` shows `batch_summary: null` inside the container, because `artifacts/batch_stats.json` is not part of the image. Mount it with `-v` if you want it.
- The image contains only `app/`, `requirements*.txt` and `artifacts/champion/`.

## Step 5: AWS deployment (Milestone 3)

**TODO**: SageMaker training and serverless endpoint, EC2 deployment, Lambda proxy, and teardown steps.