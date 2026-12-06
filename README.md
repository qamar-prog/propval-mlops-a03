# PropVal Analytics — MLOps Assignment 03

Residential valuation pipeline: Airflow retraining and batch scoring, a FastAPI champion service, a Streamlit card, and AWS Free Tier scripts.

## Layout

```
mlops_a03_starter/
├── dags/
│   ├── retrain_and_promote_pipeline.py
│   └── batch_scoring_pipeline.py
├── include/
│   ├── __init__.py
│   └── ml/
│       ├── __init__.py
│       ├── load_data.py
│       ├── preprocess.py
│       ├── train.py
│       └── evaluate.py
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── frontend/
│   └── app.py
├── client/
│   └── test_client.py
├── aws/
│   ├── sagemaker_train.py
│   └── lambda_function.py
├── data/
├── artifacts/
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisite (local baseline)

From this directory:

```bash
pip install -r requirements.txt
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
```

Copy `.env.example` to `.env` before running the API. Do not commit `.env`, CSV splits, or `model.joblib`.
