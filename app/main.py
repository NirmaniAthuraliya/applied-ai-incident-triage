import json
import os
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fm_service.handover_service import (
    BEDROCK_REGION,
    MODEL_ID,
    generate_handover_brief,
)

load_dotenv(".env")

SAGEMAKER_REGION = os.environ.get("AWS_DEFAULT_REGION", "ap-south-1").strip()
ENDPOINT_NAME = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "incident-triage-serverless").strip()

app = FastAPI(
    title="Applied AI Incident Triage API",
    description="Combines SageMaker Serverless severity classification (Part A) with Bedrock Nova Lite shift-handover generation (Part B).",
    version="1.0.0",
)


class IncidentRequest(BaseModel):
    incident_type: str = Field(..., examples=["electrical"])
    zone: str = Field(..., examples=["Zone_C_Electrical"])
    equipment: str = Field(..., examples=["generator"])
    shift: str = Field(..., examples=["night"])
    injury_reported: int = Field(..., ge=0, le=1, examples=[1])
    workers_affected: int = Field(..., ge=1, examples=[2])
    description: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        examples=[
            "Reported by: John Perera, reachable at 0771234567 or john.perera@example.com (EMP-4821). Generator panel sparked during night changeover."
        ],
    )


def _parse_ml_response(raw: Any) -> tuple[str, float]:
    severity = "Unknown"
    confidence = 0.0

    if isinstance(raw, dict):
        pred = (
            raw.get("predictions")
            if "predictions" in raw
            else raw.get("prediction", raw.get("predicted_severity"))
        )
        if isinstance(pred, list) and pred:
            severity = str(pred[0])
        elif pred is not None:
            severity = str(pred)

        conf = raw.get("confidence")
        if isinstance(conf, list) and conf and isinstance(conf[0], (int, float)):
            confidence = float(conf[0])
        elif isinstance(conf, (int, float)):
            confidence = float(conf)
        elif isinstance(raw.get("probabilities"), list) and raw["probabilities"]:
            probs = raw["probabilities"][0]
            if isinstance(probs, list) and probs:
                confidence = float(max(probs))
            elif isinstance(probs, (int, float)):
                confidence = float(max(raw["probabilities"]))
    elif isinstance(raw, list) and raw:
        severity = str(raw[0])

    return severity, round(confidence, 4)


def invoke_severity_endpoint(metadata: dict) -> dict:
    cfg = Config(connect_timeout=5, read_timeout=45, retries={"max_attempts": 2})
    runtime = boto3.client("sagemaker-runtime", region_name=SAGEMAKER_REGION, config=cfg)
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(metadata),
    )
    raw_body = json.loads(response["Body"].read().decode("utf-8"))
    severity, confidence = _parse_ml_response(raw_body)
    return {
        "predicted_severity": severity,
        "confidence": confidence,
        "raw_ml_response": raw_body,
    }


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "sagemaker_region": SAGEMAKER_REGION,
        "sagemaker_endpoint": ENDPOINT_NAME,
        "bedrock_region": BEDROCK_REGION,
        "bedrock_model_id": MODEL_ID,
    }


@app.post("/triage")
def triage_incident(request: IncidentRequest) -> dict:
    metadata = {
        "incident_type": request.incident_type,
        "zone": request.zone,
        "equipment": request.equipment,
        "shift": request.shift,
        "injury_reported": request.injury_reported,
        "workers_affected": request.workers_affected,
    }

    try:
        ml_result = invoke_severity_endpoint(metadata)
    except (ClientError, BotoCoreError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"SageMaker endpoint invocation failed: {exc}",
        ) from exc

    try:
        handover = generate_handover_brief(
            incident_metadata=metadata,
            predicted_severity=ml_result["predicted_severity"],
            confidence=ml_result["confidence"],
            free_text_description=request.description,
        )
    except ClientError as exc:
        err = exc.response.get("Error", {})
        handover = {
            "status": "unavailable",
            "error_code": err.get("Code", "ClientError"),
            "message": err.get("Message", str(exc)),
            "brief": None,
        }
    except BotoCoreError as exc:
        handover = {
            "status": "unavailable",
            "error_code": type(exc).__name__,
            "message": str(exc),
            "brief": None,
        }

    return {
        "classification": ml_result,
        "handover": handover,
    }
