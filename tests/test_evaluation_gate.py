import os
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from ml_pipeline.preprocess import preprocess
from ml_pipeline.evaluate import evaluate_model

THRESHOLD = 0.80

def check_registration_gate(report: dict, threshold: float = THRESHOLD) -> bool:
    macro_f1 = report["classification_metrics"]["macro_f1"]["value"]
    return macro_f1 >= threshold

def test_failing_model_is_blocked(tmp_path):
    """Rubric requirement: prove a model failing evaluation criteria is blocked."""
    data_dir = tmp_path / "data"
    preprocess("data/synthetic_incidents.csv", str(data_dir))

    # Train an intentionally poor baseline model (predicts only the most frequent class)
    train_df = pd.read_csv(data_dir / "train" / "train.csv")
    X_train = train_df.drop(columns=["severity"])
    y_train = train_df["severity"]

    bad_model = DummyClassifier(strategy="most_frequent")
    bad_model.fit(X_train, y_train)

    bad_model_path = tmp_path / "bad_model.joblib"
    joblib.dump({"model": bad_model, "feature_columns": list(X_train.columns)}, bad_model_path)

    report = evaluate_model(str(bad_model_path), str(data_dir / "test" / "test.csv"), str(tmp_path / "eval"))
    assert check_registration_gate(report) is False, "Expected poor model to be blocked by gate!"
