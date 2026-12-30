# Applied AI Incident Triage

End-to-end MLOps and Generative AI incident triage service combining a SageMaker Serverless severity classifier (Part A) with an Amazon Bedrock shift-handover generator (Part B) behind a unified FastAPI application.

## Architecture

1. **Part A — Tabular Severity Classification (`ml_pipeline/`, `ap-south-1`)**
   - 5-step SageMaker Pipeline (`preprocess.py` → `train.py` → `evaluate.py` → Model Registry approval gate).
   - Approved model version registered in `IncidentTriageModelGroup` (v1) with `macro_f1: 1.0` and `accuracy: 1.0` on clean synthetic data (`data/synthetic_incidents.csv`).
   - GitHub Actions CI/CD (`.github/workflows/deploy-model.yml`) deploys the approved model to the `incident-triage-serverless` SageMaker Serverless endpoint (`ap-south-1`).

2. **Part B — Shift-Handover Generation (`fm_service/handover_service.py`)**
   - Regex-based local PII redaction (emails, phone numbers, `EMP-*` IDs, and labeled reporter/caller/supervisor names) before text leaves the app.
   - Amazon Bedrock Converse API integration (Amazon Nova Lite) with optional Guardrail enforcement (`BEDROCK_GUARDRAIL_ID`, `BEDROCK_GUARDRAIL_VERSION`), markdown JSON-fence stripping, and Pydantic v2 schema validation (`HandoverBrief`).

3. **Unified API (`app/main.py`)**
   - `GET /health` — Reports active SageMaker and Bedrock region/model configuration (`ap-south-1` / `apac.amazon.nova-lite-v1:0`).
   - `POST /triage` — Calls the live `incident-triage-serverless` endpoint in `ap-south-1`, passes predicted severity and redacted description to `generate_handover_brief`, and degrades gracefully (`"status": "unavailable"`) if Bedrock returns a `ClientError` or `BotoCoreError`.

```mermaid
flowchart TD
    subgraph PartA["Part A - ML Pipeline and CI/CD (ap-south-1)"]
        Data["data/synthetic_incidents.csv"] --> S3["Amazon S3<br/>applied-ai-triage-nirmani-2026"]
        S3 --> Pipe["5-Step SageMaker Pipeline<br/>Preprocess -> Train -> Evaluate<br/>-> MacroF1 Gate (>=0.80) -> Register"]
        Pipe --> Reg["Model Registry<br/>IncidentTriageModelGroup/1 (Approved)"]
        Reg --> GHA["GitHub Actions CI/CD<br/>deploy-model.yml (9874f13)"]
        GHA --> EP["SageMaker Serverless Endpoint<br/>incident-triage-serverless (InService)"]
    end

    subgraph Runtime["Part B and Unified Inference Service (FastAPI)"]
        User["Client / Swagger UI"] --> API["app/main.py<br/>GET /health | POST /triage"]
        API --> HO["fm_service/handover_service.py<br/>Regex PII Redaction -> Fence Strip<br/>-> Pydantic HandoverBrief Validation"]
        HO -->|"Converse API + Optional Guardrail"| BR["Amazon Bedrock (ap-south-1)<br/>apac.amazon.nova-lite-v1:0"]
        BR -. "ThrottlingException (0.0 quota)" .-> FB["Graceful Fallback<br/>HTTP 200 | status: unavailable"]
    end

    EP <-->|"POST /triage (SigV4 / IAM)"| API
```

## Repository Structure

```text
.
├── .github/workflows/deploy-model.yml   # CI/CD deployment to SageMaker Serverless
├── app/main.py                          # FastAPI service (/health, /triage)
├── data/synthetic_incidents.csv         # Synthetic incident dataset
├── docs/
│   ├── evidence/                        # Screenshots of CI/CD, endpoint, API, tests & Bedrock limit
│   └── technical_decision_note.md       # 1-page architecture & constraint note
├── fm_service/handover_service.py       # PII redaction, Bedrock Converse & Pydantic validation
├── ml_pipeline/                         # SageMaker Pipeline scripts
├── tests/
│   ├── test_api.py                      # FastAPI endpoint & fallback tests (mocked)
│   ├── test_evaluation_gate.py          # Model evaluation gate test
│   └── test_handover_service.py         # PII, fence-strip, guardrail & schema tests (mocked)
└── requirements.txt
```

## Setup & Configuration

Create a local `.env` file (excluded from git via `.gitignore`):

```env
AWS_ACCESS_KEY_ID=<your-iam-key-id>
AWS_SECRET_ACCESS_KEY=<your-iam-secret>
AWS_DEFAULT_REGION=ap-south-1
S3_BUCKET=applied-ai-triage-nirmani-2026
SAGEMAKER_ROLE_ARN=<your-sagemaker-role-arn>

BEDROCK_REGION=ap-south-1
BEDROCK_MODEL_ID=apac.amazon.nova-lite-v1:0
BEDROCK_GUARDRAIL_ID=
BEDROCK_GUARDRAIL_VERSION=
```

Install dependencies and run locally:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -v
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to test `POST /triage` interactively.

## Current Verification Status

- **Part A (Live in `ap-south-1`):** All 5 SageMaker Pipeline steps succeeded, CI/CD Run #1 (`9874f13` on `main`) passed in `3m 34s`, and `incident-triage-serverless` returned `{"predictions": ["Critical"], "confidence": [0.7945]}` via `POST /triage`.
- **Automated Tests:** 10 offline unit/API tests passing in `1.39s` (`test_api.py`, `test_evaluation_gate.py`, `test_handover_service.py`).
- **Part B Live Invocation:** Blocked by AWS Free Plan account-level Bedrock throttling (`ThrottlingException: Too many tokens per day`) across both `ap-south-1` and `us-east-1` as of December 30, 2026; see `docs/technical_decision_note.md`.
