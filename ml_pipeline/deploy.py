from datetime import datetime, timezone
import json
import os
import sys
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv(".env")

REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION", "ap-south-1")
ROLE = os.environ["SAGEMAKER_ROLE_ARN"]
MODEL_PACKAGE_GROUP = "IncidentTriageModelGroup"
ENDPOINT_NAME = "incident-triage-serverless"


def get_latest_approved_model_package(sm_client) -> str:
    resp = sm_client.list_model_packages(
        ModelPackageGroupName=MODEL_PACKAGE_GROUP,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    summaries = resp.get("ModelPackageSummaryList", [])
    if not summaries:
        print(f"ERROR: No Approved model found in {MODEL_PACKAGE_GROUP}. Deployment blocked.")
        sys.exit(1)
    arn = summaries[0]["ModelPackageArn"]
    print(f"Found latest Approved model package: {arn}")
    return arn


def deploy_serverless(sm_client, model_package_arn: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    model_name = f"incident-triage-model-{stamp}"
    config_name = f"incident-triage-config-{stamp}"

    print(f"Creating SageMaker model: {model_name}")
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={"ModelPackageName": model_package_arn},
        ExecutionRoleArn=ROLE,
    )

    print(f"Creating serverless endpoint config: {config_name}")
    sm_client.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "ServerlessConfig": {
                    "MemorySizeInMB": 2048,
                    "MaxConcurrency": 2,
                },
            }
        ],
    )

    try:
        sm_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
        print(f"Updating existing endpoint: {ENDPOINT_NAME}")
        sm_client.update_endpoint(
            EndpointName=ENDPOINT_NAME,
            EndpointConfigName=config_name,
        )
    except ClientError as exc:
        if (
            exc.response["Error"]["Code"] == "ValidationException"
            and "Could not find endpoint" in str(exc)
        ):
            print(f"Creating new endpoint: {ENDPOINT_NAME}")
            sm_client.create_endpoint(
                EndpointName=ENDPOINT_NAME,
                EndpointConfigName=config_name,
            )
        else:
            raise

    print(f"Waiting for {ENDPOINT_NAME} to reach InService (usually ~2-5 minutes)...")
    waiter = sm_client.get_waiter("endpoint_in_service")
    waiter.wait(EndpointName=ENDPOINT_NAME)
    print(f"Endpoint {ENDPOINT_NAME} is InService.")
    return ENDPOINT_NAME


def smoke_test_inference(endpoint_name: str):
    runtime = boto3.client("sagemaker-runtime", region_name=REGION)
    sample_payload = {
        "incident_type": "electrical",
        "zone": "Zone_C_Electrical",
        "equipment": "generator",
        "shift": "night",
        "injury_reported": 1,
        "workers_affected": 2,
    }
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(sample_payload),
    )
    result = json.loads(response["Body"].read().decode("utf-8"))
    print("Authenticated smoke test succeeded:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sm = boto3.client("sagemaker", region_name=REGION)
    approved_arn = get_latest_approved_model_package(sm)
    endpoint = deploy_serverless(sm, approved_arn)
    smoke_test_inference(endpoint)
