import os
import boto3
from dotenv import load_dotenv
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep

load_dotenv()

REGION = os.environ["AWS_DEFAULT_REGION"]
BUCKET = os.environ["S3_BUCKET"]
ROLE = os.environ["SAGEMAKER_ROLE_ARN"]
PIPELINE_NAME = "IncidentTriagePipeline"
MODEL_PACKAGE_GROUP = "IncidentTriageModelGroup"
PREFIX = "incident-triage"
INSTANCE_TYPE = "ml.t3.medium"


def upload_dataset() -> str:
    s3 = boto3.client("s3", region_name=REGION)
    key = f"{PREFIX}/raw/synthetic_incidents.csv"
    s3.upload_file("data/synthetic_incidents.csv", BUCKET, key)
    s3_uri = f"s3://{BUCKET}/{key}"
    print(f"Uploaded synthetic dataset to {s3_uri}")
    return s3_uri


def build_pipeline(input_data_uri: str) -> Pipeline:
    boto_session = boto3.Session(region_name=REGION)
    pipeline_session = PipelineSession(boto_session=boto_session, default_bucket=BUCKET)

    # Pipeline parameters
    input_data_param = ParameterString(name="InputData", default_value=input_data_uri)
    f1_threshold_param = ParameterFloat(name="MacroF1Threshold", default_value=0.80)
    approval_status_param = ParameterString(
        name="ModelApprovalStatus", default_value="PendingManualApproval"
    )

    # 1. Preprocessing Step (ml.t3.medium)
    preprocess_processor = SKLearnProcessor(
        framework_version="1.2-1",
        instance_type=INSTANCE_TYPE,
        instance_count=1,
        base_job_name=f"{PREFIX}-preprocess",
        role=ROLE,
        sagemaker_session=pipeline_session,
    )
    step_preprocess = ProcessingStep(
        name="PreprocessIncidentData",
        step_args=preprocess_processor.run(
            code="ml_pipeline/preprocess.py",
            inputs=[
                ProcessingInput(
                    source=input_data_param,
                    destination="/opt/ml/processing/input",
                )
            ],
            outputs=[
                ProcessingOutput(output_name="train", source="/opt/ml/processing/output/train"),
                ProcessingOutput(output_name="test", source="/opt/ml/processing/output/test"),
            ],
        ),
    )

    # 2. Training Step via SKLearnProcessor (uses ml.t3.medium processing quota)
    train_processor = SKLearnProcessor(
        framework_version="1.2-1",
        instance_type=INSTANCE_TYPE,
        instance_count=1,
        base_job_name=f"{PREFIX}-train",
        role=ROLE,
        sagemaker_session=pipeline_session,
    )
    step_train = ProcessingStep(
        name="TrainSeverityClassifier",
        step_args=train_processor.run(
            code="ml_pipeline/train.py",
            inputs=[
                ProcessingInput(
                    source=step_preprocess.properties.ProcessingOutputConfig.Outputs[
                        "train"
                    ].S3Output.S3Uri,
                    destination="/opt/ml/processing/train",
                )
            ],
            outputs=[
                ProcessingOutput(output_name="model", source="/opt/ml/processing/model"),
            ],
            arguments=[
                "--train-dir", "/opt/ml/processing/train",
                "--model-dir", "/opt/ml/processing/model",
                "--n-estimators", "100",
                "--max-depth", "8",
                "--archive-model",
            ],
        ),
    )

    model_data_uri = Join(
        on="/",
        values=[
            step_train.properties.ProcessingOutputConfig.Outputs["model"].S3Output.S3Uri,
            "model.tar.gz",
        ],
    )

    # 3. Evaluation Step (ml.t3.medium)
    eval_processor = SKLearnProcessor(
        framework_version="1.2-1",
        instance_type=INSTANCE_TYPE,
        instance_count=1,
        base_job_name=f"{PREFIX}-evaluate",
        role=ROLE,
        sagemaker_session=pipeline_session,
    )
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )
    step_eval = ProcessingStep(
        name="EvaluateClassifier",
        step_args=eval_processor.run(
            code="ml_pipeline/evaluate.py",
            inputs=[
                ProcessingInput(
                    source=step_train.properties.ProcessingOutputConfig.Outputs[
                        "model"
                    ].S3Output.S3Uri,
                    destination="/opt/ml/processing/model",
                ),
                ProcessingInput(
                    source=step_preprocess.properties.ProcessingOutputConfig.Outputs[
                        "test"
                    ].S3Output.S3Uri,
                    destination="/opt/ml/processing/test",
                ),
            ],
            outputs=[
                ProcessingOutput(
                    output_name="evaluation",
                    source="/opt/ml/processing/evaluation",
                )
            ],
        ),
        property_files=[evaluation_report],
    )

    # 4. Model Registration Step (runs only if ConditionStep passes)
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=Join(
                on="/",
                values=[
                    step_eval.arguments["ProcessingOutputConfig"]["Outputs"][0]["S3Output"][
                        "S3Uri"
                    ],
                    "evaluation.json",
                ],
            ),
            content_type="application/json",
        )
    )

    model = SKLearnModel(
        model_data=model_data_uri,
        entry_point="train.py",
        source_dir="ml_pipeline",
        framework_version="1.2-1",
        py_version="py3",
        role=ROLE,
        sagemaker_session=pipeline_session,
    )

    step_register = ModelStep(
        name="RegisterSeverityModel",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_PACKAGE_GROUP,
            approval_status=approval_status_param,
            model_metrics=model_metrics,
        ),
    )

    # 5. Evaluation Gate (ConditionStep)
    cond_f1 = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=step_eval.name,
            property_file=evaluation_report,
            json_path="classification_metrics.macro_f1.value",
        ),
        right=f1_threshold_param,
    )

    step_cond = ConditionStep(
        name="CheckMacroF1Gate",
        conditions=[cond_f1],
        if_steps=[step_register],
        else_steps=[],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[input_data_param, f1_threshold_param, approval_status_param],
        steps=[step_preprocess, step_train, step_eval, step_cond],
        sagemaker_session=pipeline_session,
    )


if __name__ == "__main__":
    s3_data_uri = upload_dataset()
    pipeline = build_pipeline(s3_data_uri)
    pipeline.upsert(role_arn=ROLE)
    execution = pipeline.start()
    print(f"Started SageMaker Pipeline execution: {execution.arn}")
    print("Waiting for pipeline execution to finish (usually ~8-12 minutes)...")
    execution.wait()
    print("Final pipeline status:", execution.describe()["PipelineExecutionStatus"])
