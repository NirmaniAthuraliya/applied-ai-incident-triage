# Technical Decision Note — Applied AI Incident Triage

## 1. Architecture & Region Consolidation
Part A uses Amazon S3 (`applied-ai-triage-nirmani-2026`), a 5-step SageMaker Pipeline, SageMaker Model Registry (`IncidentTriageModelGroup` v1), GitHub Actions CI/CD (`.github/workflows/deploy-model.yml`, Run #1 on commit `9874113`, `3m 34s`), and a SageMaker Serverless Inference endpoint (`incident-triage-serverless`) consolidated in **Asia Pacific (Mumbai) `ap-south-1`**. Serverless Inference was chosen over always-on instance endpoints because it scales to zero between requests, keeping idle costs low for a prototype workload (at the tradeoff of an expected ~10–60s cold start on the first call).

## 2. Evaluation Gate & Dataset Limitation
The pipeline evaluation gate (`ml_pipeline/evaluate.py`, verified by `tests/test_evaluation_gate.py`) logged `macro_f1: 1.0` and `accuracy: 1.0`. These scores reflect clean, separable synthetic data (`data/synthetic_incidents.csv`) and do not represent expected generalization on noisy real-world incident reports. Production deployment would require labeled historical incidents, stratified error analysis, and drift monitoring.

## 3. GenAI Safety, PII & Structured Output Controls
`fm_service/handover_service.py` applies defense-in-depth around the Amazon Bedrock Converse API:
- **Pre-call PII redaction:** Local regex masking removes emails, phone numbers, `EMP-*` identifiers, and labeled reporter/caller/supervisor names before text reaches Bedrock.
- **Prompt-injection mitigation:** The system prompt instructs the model to treat incident descriptions strictly as data, and `guardrailConfig` activates automatically once `BEDROCK_GUARDRAIL_ID` and `BEDROCK_GUARDRAIL_VERSION` are set.
- **Strict output validation:** Markdown code fences are stripped before parsing against the `HandoverBrief` Pydantic v2 schema (`requires_human_review` defaults to `True`), returning `validation_error` instead of unverified text on malformed output.

## 4. Observed AWS Free Plan & Bedrock Quota Constraint
Live Bedrock invocation was tested across both `ap-south-1` and `us-east-1` on December 29–30, 2026:
- **`ap-south-1` (Mumbai):** Service Quotas reported `0.0` for Nova daily token quotas; invoking `apac.amazon.nova-lite-v1:0` returned `ThrottlingException: Too many tokens per day, please wait before trying again.` both on December 29 and after a ~12-hour wait on December 30.
- **`us-east-1` (N. Virginia):** Console access was blocked by the AWS Free Plan project assignment and Organizations SCP (`p-bh4oesxe`, explicitly denying `bedrock:ListMarketplaceModelEndpoints`). SDK calls to `us.amazon.nova-lite-v1:0`, `amazon.nova-lite-v1:0`, `us.amazon.nova-micro-v1:0`, and `amazon.nova-micro-v1:0` returned the same `ThrottlingException`.

Because newly created AWS accounts typically require Support-assisted initialization to move Bedrock quotas off `0`, the API handles this constraint via **graceful degradation** in `POST /triage`: live SageMaker classification (`Critical`, confidence `0.7945`) completes with HTTP `200`, while `handover` returns `{"status": "unavailable", "error_code": "ThrottlingException", "brief": null}`. Redaction, fence stripping, guardrail blocking, schema validation, and fallback behavior are verified by 10 offline mocked tests.

## 5. Security & Operational Next Steps
- Rotate the IAM access key used during initial local setup and keep `.env` excluded via `.gitignore`.
- Once AWS Support lifts the `ap-south-1` Bedrock token quota, create a Bedrock Guardrail (content filters, prompt-attack protection, PII anonymization), set `BEDROCK_GUARDRAIL_ID` and `BEDROCK_GUARDRAIL_VERSION`, and capture live Converse output without code changes.
