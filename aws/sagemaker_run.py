"""Run PropVal training and serverless inference on Amazon SageMaker AI, using boto3 only.

Run from the repository root (AWS credentials come from `aws configure` or environment variables):

    python aws/sagemaker_run.py train  --role-arn arn:aws:iam::<ACCOUNT_ID>:role/<SAGEMAKER_ROLE>
    python aws/sagemaker_run.py deploy --role-arn arn:aws:iam::<ACCOUNT_ID>:role/<SAGEMAKER_ROLE>
    python aws/sagemaker_run.py invoke
    python aws/sagemaker_run.py delete

Add --dry-run to any command to print every AWS request without calling AWS.
"""

import argparse
import io
import json
import os
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_SCRIPT = ROOT / "aws" / "sagemaker_train.py"
TMP_DIR = ROOT / "artifacts" / "tmp"

PREFIX = "propval"
FRAMEWORK_TAG = "1.2-1-cpu-py3"  # SageMaker scikit-learn container, scikit-learn 1.2
# Registry accounts for the SageMaker scikit-learn images. Only regions I could confirm are listed;
# for another region look up the account in "Docker Registry Paths and Example Code" in the AWS docs.
SKLEARN_REGISTRY = {"us-east-1": "683313688378", "us-west-1": "746614075791"}

MODEL_NAME = "propval-model"
ENDPOINT_CONFIG_NAME = "propval-endpoint-config"
ENDPOINT_NAME = "propval-serverless"

SAMPLE_PAYLOAD = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984126984126984,
    "AveBedrms": 1.0238095238095237, "Population": 322.0,
    "AveOccup": 2.5555555555555554, "Latitude": 37.88, "Longitude": -122.23,
}


# ---------------------------------------------------------------------
# Dry-run support: a stand-in client that prints requests instead of sending them
# ---------------------------------------------------------------------
class DryWaiter:
    def __init__(self, name):
        self.name = name

    def wait(self, **kwargs):
        print(f"[dry-run] waiter {self.name}.wait({json.dumps(kwargs, default=str)})")


class DryClient:
    RESPONSES = {
        "get_caller_identity": lambda: {"Account": "123456789012"},
        "describe_training_job": lambda: {
            "TrainingJobStatus": "Completed",
            "SecondaryStatus": "Completed",
            "ModelArtifacts": {"S3ModelArtifacts": "s3://sagemaker-us-east-1-123456789012/propval/output/job/output/model.tar.gz"},
            "TrainingTimeInSeconds": 90,
            "BillableTimeInSeconds": 90,
            "FinalMetricDataList": [],
        },
        "describe_endpoint": lambda: {"EndpointStatus": "InService"},
        "invoke_endpoint": lambda: {"Body": io.BytesIO(b'{"predictions": [4.4258]}')},
    }

    def __init__(self, name):
        self._name = name

    def __getattr__(self, method):
        def call(*args, **kwargs):
            if method == "get_waiter":
                return DryWaiter(args[0])
            shown = {k: ("<payload>" if k == "Body" else v) for k, v in kwargs.items()}
            print(f"[dry-run] {self._name}.{method}({json.dumps(shown, indent=2, default=str)})")
            return self.RESPONSES.get(method, lambda: {})()
        return call


def make_clients(args):
    if args.dry_run:
        return DryClient("s3"), DryClient("sagemaker"), DryClient("sagemaker-runtime"), DryClient("sts")
    import boto3

    kw = {"region_name": args.region}
    return (
        boto3.client("s3", **kw),
        boto3.client("sagemaker", **kw),
        boto3.client("sagemaker-runtime", **kw),
        boto3.client("sts", **kw),
    )


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def state_path(args) -> Path:
    return TMP_DIR / ("sagemaker_state.dryrun.json" if args.dry_run else "sagemaker_state.json")


def load_state(args) -> dict:
    path = state_path(args)
    if not path.is_file():
        sys.exit(f"No saved state at {path}. Run the 'train' command first.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(args, state: dict) -> None:
    path = state_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def image_uri(region: str) -> str:
    if region not in SKLEARN_REGISTRY:
        sys.exit(
            f"Region {region} is not in my confirmed list ({', '.join(SKLEARN_REGISTRY)}). "
            "Use us-east-1, or add the registry account for your region from the AWS docs."
        )
    return f"{SKLEARN_REGISTRY[region]}.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:{FRAMEWORK_TAG}"


def default_bucket(args, sts, s3) -> str:
    account = sts.get_caller_identity()["Account"]
    bucket = f"sagemaker-{args.region}-{account}"  # the same name the SageMaker SDK uses as its default
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        params = {"Bucket": bucket}
        if args.region != "us-east-1":
            params["CreateBucketConfiguration"] = {"LocationConstraint": args.region}
        s3.create_bucket(**params)
    return bucket


def require_role(args) -> str:
    role = args.role_arn or os.environ.get("SAGEMAKER_ROLE_ARN")
    if not role and args.dry_run:
        return "arn:aws:iam::123456789012:role/PlaceholderSageMakerRole"
    if not role:
        sys.exit("Provide --role-arn (or set SAGEMAKER_ROLE_ARN): the SageMaker execution role.")
    return role


def source_tarball(dest: Path) -> None:
    """tar.gz holding the training script at its root (SageMaker script mode)."""
    with tarfile.open(dest, "w:gz") as tar:
        tar.add(TRAIN_SCRIPT, arcname="sagemaker_train.py")


def repack_model(src: Path, dest: Path) -> None:
    """Copy model.tar.gz and add code/sagemaker_train.py so the container can find the inference functions."""
    with tarfile.open(src) as tin, tarfile.open(dest, "w:gz") as tout:
        for member in tin.getmembers():
            tout.addfile(member, tin.extractfile(member) if member.isfile() else None)
        tout.add(TRAIN_SCRIPT, arcname="code/sagemaker_train.py")


def split_s3_uri(uri: str):
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key


# ---------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------
def cmd_train(args):
    s3, sm, _, sts = make_clients(args)
    role = require_role(args)
    image = image_uri(args.region)
    bucket = default_bucket(args, sts, s3)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    job_name = f"propval-train-{stamp}"
    base = f"s3://{bucket}/{PREFIX}"

    # 1. Upload the data channels: train = baseline + new batch, validation = eval holdout
    uploads = {
        "baseline_train.csv": f"{PREFIX}/train/baseline_train.csv",
        "new_batch.csv": f"{PREFIX}/train/new_batch.csv",
        "eval_holdout.csv": f"{PREFIX}/validation/eval_holdout.csv",
    }
    for filename, key in uploads.items():
        local = DATA_DIR / filename
        if not local.is_file():
            sys.exit(f"Missing {local}. Run the starter pipeline first (include/ml/load_data.py).")
        s3.upload_file(Filename=str(local), Bucket=bucket, Key=key)

    # 2. Upload the training script as sourcedir.tar.gz
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    local_source = TMP_DIR / "sourcedir.tar.gz"
    source_tarball(local_source)
    source_key = f"{PREFIX}/code/{job_name}/sourcedir.tar.gz"
    s3.upload_file(Filename=str(local_source), Bucket=bucket, Key=source_key)

    # 3. Start the managed training job (script mode: hyperparameters are JSON-encoded strings)
    hyperparameters = {
        "sagemaker_program": "sagemaker_train.py",
        "sagemaker_submit_directory": f"s3://{bucket}/{source_key}",
        "sagemaker_region": args.region,
        "sagemaker_job_name": job_name,
        "random-state": 42,
    }

    def channel(name, prefix):
        return {
            "ChannelName": name,
            "ContentType": "text/csv",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"{base}/{prefix}/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }

    sm.create_training_job(
        TrainingJobName=job_name,
        RoleArn=role,
        AlgorithmSpecification={
            "TrainingImage": image,
            "TrainingInputMode": "File",
            "MetricDefinitions": [
                {"Name": "validation:rmse", "Regex": "validation_rmse=([0-9\\.]+);"},
                {"Name": "validation:mae", "Regex": "validation_mae=([0-9\\.]+);"},
                {"Name": "validation:r2", "Regex": "validation_r2=([0-9\\.]+);"},
            ],
        },
        HyperParameters={k: json.dumps(v) for k, v in hyperparameters.items()},
        InputDataConfig=[channel("train", "train"), channel("validation", "validation")],
        OutputDataConfig={"S3OutputPath": f"{base}/output"},
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": 900},
    )
    print(f"Started training job {job_name} on {args.instance_type}. Waiting...")

    # 4. Wait and report
    sm.get_waiter("training_job_completed_or_stopped").wait(
        TrainingJobName=job_name, WaiterConfig={"Delay": 15, "MaxAttempts": 120}
    )
    info = sm.describe_training_job(TrainingJobName=job_name)
    status = info["TrainingJobStatus"]
    if status != "Completed":
        sys.exit(f"Training job ended with status {status}: {info.get('FailureReason', 'see CloudWatch logs')}")

    artifact = info["ModelArtifacts"]["S3ModelArtifacts"]
    save_state(args, {
        "region": args.region, "bucket": bucket, "role_arn": role, "image": image,
        "training_job_name": job_name, "model_artifact": artifact,
    })
    print(f"Training status      : {status}")
    print(f"Billable seconds     : {info.get('BillableTimeInSeconds')}")
    print(f"Model artifact (S3)  : {artifact}")
    for metric in info.get("FinalMetricDataList", []):
        print(f"  {metric['MetricName']} = {metric['Value']}")


def cmd_deploy(args):
    s3, sm, _, _ = make_clients(args)
    state = load_state(args)
    role = args.role_arn or os.environ.get("SAGEMAKER_ROLE_ARN") or state["role_arn"]
    bucket, region = state["bucket"], state["region"]

    # 1. Repack: model.tar.gz + code/sagemaker_train.py
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    original = TMP_DIR / "model_original.tar.gz"
    repacked = TMP_DIR / "model_with_code.tar.gz"
    src_bucket, src_key = split_s3_uri(state["model_artifact"])
    s3.download_file(Bucket=src_bucket, Key=src_key, Filename=str(original))
    if args.dry_run:  # nothing was downloaded, so build a placeholder archive
        with tarfile.open(original, "w:gz") as tar:
            data = b"placeholder"
            info = tarfile.TarInfo("model.joblib")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    repack_model(original, repacked)
    repacked_key = f"{PREFIX}/output/{state['training_job_name']}/model_with_code.tar.gz"
    s3.upload_file(Filename=str(repacked), Bucket=bucket, Key=repacked_key)
    model_uri = f"s3://{bucket}/{repacked_key}"

    # 2. Model, serverless endpoint configuration, endpoint
    sm.create_model(
        ModelName=MODEL_NAME,
        ExecutionRoleArn=role,
        PrimaryContainer={
            "Image": state["image"],
            "ModelDataUrl": model_uri,
            "Environment": {
                "SAGEMAKER_PROGRAM": "sagemaker_train.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": model_uri,
                "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                "SAGEMAKER_REGION": region,
            },
        },
    )
    sm.create_endpoint_config(
        EndpointConfigName=ENDPOINT_CONFIG_NAME,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": MODEL_NAME,
            "ServerlessConfig": {"MemorySizeInMB": args.memory_mb, "MaxConcurrency": args.max_concurrency},
        }],
    )
    sm.create_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=ENDPOINT_CONFIG_NAME)
    print(f"Creating serverless endpoint {ENDPOINT_NAME} ({args.memory_mb} MB, concurrency {args.max_concurrency}). Waiting...")
    sm.get_waiter("endpoint_in_service").wait(
        EndpointName=ENDPOINT_NAME, WaiterConfig={"Delay": 15, "MaxAttempts": 80}
    )
    status = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointStatus"]
    print(f"Endpoint {ENDPOINT_NAME} status: {status}")
    state["endpoint_name"] = ENDPOINT_NAME
    save_state(args, state)


def cmd_invoke(args):
    _, _, runtime, _ = make_clients(args)
    payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8")) if args.payload_file else SAMPLE_PAYLOAD
    body = json.dumps(payload)
    print(f"Invoking {ENDPOINT_NAME} {args.runs} time(s). The first call may include a cold start.")
    for i in range(1, args.runs + 1):
        start = time.perf_counter()
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME, ContentType="application/json", Accept="application/json", Body=body
        )
        result = response["Body"].read().decode("utf-8")
        elapsed = (time.perf_counter() - start) * 1000
        print(f"call {i}: {elapsed:8.1f} ms  ->  {result}")


def cmd_delete(args):
    _, sm, _, _ = make_clients(args)
    for label, fn, kwargs in (
        ("endpoint", sm.delete_endpoint, {"EndpointName": ENDPOINT_NAME}),
        ("endpoint config", sm.delete_endpoint_config, {"EndpointConfigName": ENDPOINT_CONFIG_NAME}),
        ("model", sm.delete_model, {"ModelName": MODEL_NAME}),
    ):
        try:
            fn(**kwargs)
            print(f"Deleted {label}: {next(iter(kwargs.values()))}")
        except Exception as exc:  # already gone, or never created
            print(f"Could not delete {label} ({exc.__class__.__name__}): {exc}")

    print("\nVerifying with list calls (all three should be empty):")
    for label, call in (
        ("endpoints", lambda: sm.list_endpoints(NameContains="propval")),
        ("endpoint configs", lambda: sm.list_endpoint_configs(NameContains="propval")),
        ("models", lambda: sm.list_models(NameContains="propval")),
    ):
        result = call()
        items = next((v for k, v in result.items() if isinstance(v, list)), [])
        print(f"  {label}: {len(items)} remaining")


def main():
    parser = argparse.ArgumentParser(description="PropVal SageMaker runner (boto3 only)")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION") or "us-east-1")
    parser.add_argument("--dry-run", action="store_true", help="print AWS requests without calling AWS")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="run the managed training job")
    p.add_argument("--role-arn")
    p.add_argument("--instance-type", default="ml.m5.large")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("deploy", help="create the serverless endpoint from the trained model")
    p.add_argument("--role-arn")
    p.add_argument("--memory-mb", type=int, default=2048, choices=[1024, 2048])
    p.add_argument("--max-concurrency", type=int, default=2)
    p.set_defaults(func=cmd_deploy)

    p = sub.add_parser("invoke", help="call the endpoint with a sample payload")
    p.add_argument("--payload-file")
    p.add_argument("--runs", type=int, default=3)
    p.set_defaults(func=cmd_invoke)

    p = sub.add_parser("delete", help="tear down endpoint, endpoint config and model")
    p.set_defaults(func=cmd_delete)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()