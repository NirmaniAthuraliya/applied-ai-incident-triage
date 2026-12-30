from unittest.mock import patch

from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _sample_payload() -> dict:
    return {
        "incident_type": "electrical",
        "zone": "Zone_C_Electrical",
        "equipment": "generator",
        "shift": "night",
        "injury_reported": 1,
        "workers_affected": 2,
        "description": (
            "Reported by: John Perera, reachable at 0771234567 or "
            "john.perera@example.com (EMP-4821). Generator panel sparked."
        ),
    }


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["sagemaker_endpoint"] == "incident-triage-serverless"


def test_triage_happy_path():
    mock_ml = {
        "predicted_severity": "Critical",
        "confidence": 0.7945,
        "raw_ml_response": {"predictions": ["Critical"], "confidence": [0.7945]},
    }
    mock_handover = {
        "status": "ok",
        "redacted_input": "Reported by: [REDACTED_NAME], ...",
        "brief": {
            "severity": "Critical",
            "executive_summary": "Generator panel sparked in Zone C.",
            "immediate_actions": ["Isolate breaker", "Dispatch safety team"],
            "escalation_team": "Electrical Safety",
            "safety_notes": "Medical check required for affected workers.",
            "requires_human_review": True,
        },
        "usage": {"inputTokens": 120, "outputTokens": 80, "totalTokens": 200},
    }

    with (
        patch("app.main.invoke_severity_endpoint", return_value=mock_ml),
        patch("app.main.generate_handover_brief", return_value=mock_handover),
    ):
        resp = client.post("/triage", json=_sample_payload())

    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"]["predicted_severity"] == "Critical"
    assert body["classification"]["confidence"] == 0.7945
    assert body["handover"]["status"] == "ok"


def test_triage_graceful_fallback_on_bedrock_throttle():
    mock_ml = {
        "predicted_severity": "Critical",
        "confidence": 0.7945,
        "raw_ml_response": {"predictions": ["Critical"], "confidence": [0.7945]},
    }
    throttle_err = ClientError(
        {
            "Error": {
                "Code": "ThrottlingException",
                "Message": "Too many tokens per day, please wait before trying again.",
            }
        },
        "Converse",
    )

    with (
        patch("app.main.invoke_severity_endpoint", return_value=mock_ml),
        patch("app.main.generate_handover_brief", side_effect=throttle_err),
    ):
        resp = client.post("/triage", json=_sample_payload())

    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"]["predicted_severity"] == "Critical"
    assert body["handover"]["status"] == "unavailable"
    assert body["handover"]["error_code"] == "ThrottlingException"
    assert body["handover"]["brief"] is None


def test_triage_rejects_invalid_payload():
    bad_payload = _sample_payload()
    bad_payload["injury_reported"] = 5
    resp = client.post("/triage", json=bad_payload)
    assert resp.status_code == 422
