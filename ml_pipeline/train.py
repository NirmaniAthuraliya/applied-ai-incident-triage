import argparse
import json
import os
import tarfile
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def model_fn(model_dir):
    """Load trained model bundle for SageMaker inference."""
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, request_content_type):
    if request_content_type == "application/json":
        payload = json.loads(request_body)
        return pd.DataFrame(payload if isinstance(payload, list) else [payload])
    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model_bundle):
    model = model_bundle["model"]
    feature_cols = model_bundle["feature_columns"]
    # Align incoming JSON columns to training schema
    encoded = pd.get_dummies(input_data, dtype=int).reindex(columns=feature_cols, fill_value=0)
    preds = model.predict(encoded).tolist()
    probs = model.predict_proba(encoded).max(axis=1).round(4).tolist()
    return {"predictions": preds, "confidence": probs}


def output_fn(prediction, response_content_type):
    return json.dumps(prediction), "application/json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument(
        "--train-dir",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"),
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    )
    parser.add_argument(
        "--archive-model",
        action="store_true",
        help="Package model.joblib into model.tar.gz inside model-dir (for ProcessingStep training).",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(os.path.join(args.train_dir, "train.csv"))
    X_train = train_df.drop(columns=["severity"])
    y_train = train_df["severity"]

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "model.joblib")
    bundle = {"model": clf, "feature_columns": list(X_train.columns)}
    joblib.dump(bundle, model_path)
    print(f"Model saved to {model_path}")

    if args.archive_model:
        tar_path = os.path.join(args.model_dir, "model.tar.gz")
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(model_path, arcname="model.joblib")
        os.remove(model_path)
        print(f"Archived model to {tar_path}")
