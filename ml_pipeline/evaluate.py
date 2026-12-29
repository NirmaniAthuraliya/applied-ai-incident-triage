import argparse
import json
import os
import tarfile
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

def evaluate_model(model_path: str, test_csv: str, output_dir: str) -> dict:
    # Extract model.tar.gz when running inside SageMaker Processing
    if model_path.endswith(".tar.gz"):
        extract_dir = "/tmp/model"
        os.makedirs(extract_dir, exist_ok=True)
        with tarfile.open(model_path) as tar:
            tar.extractall(path=extract_dir)
        model_file = os.path.join(extract_dir, "model.joblib")
    else:
        model_file = model_path

    bundle = joblib.load(model_file)
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]

    test_df = pd.read_csv(test_csv)
    X_test = test_df.drop(columns=["severity"]).reindex(columns=feature_cols, fill_value=0)
    y_test = test_df["severity"]

    preds = model.predict(X_test)
    macro_f1 = round(float(f1_score(y_test, preds, average="macro")), 4)
    accuracy = round(float(accuracy_score(y_test, preds)), 4)

    report = {
        "classification_metrics": {
            "macro_f1": {"value": macro_f1},
            "accuracy": {"value": accuracy},
        }
    }

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"Evaluation complete: Macro F1 = {macro_f1}, Accuracy = {accuracy}")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/opt/ml/processing/model/model.tar.gz")
    parser.add_argument("--test-csv", type=str, default="/opt/ml/processing/test/test.csv")
    parser.add_argument("--output-dir", type=str, default="/opt/ml/processing/evaluation")
    args = parser.parse_args()
    evaluate_model(args.model_path, args.test_csv, args.output_dir)
