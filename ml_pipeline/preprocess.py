import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = ["incident_type", "zone", "equipment", "shift", "injury_reported", "workers_affected"]
TARGET = "severity"

def preprocess(input_path: str, output_dir: str):
    df = pd.read_csv(input_path)
    df = df[FEATURES + [TARGET]].dropna()

    # Deterministic one-hot encoding for categorical columns
    X = pd.get_dummies(df[FEATURES], columns=["incident_type", "zone", "equipment", "shift"], dtype=int)
    y = df[TARGET]

    processed = pd.concat([X, y], axis=1)
    train_df, test_df = train_test_split(processed, test_size=0.2, random_state=42, stratify=y)

    os.makedirs(os.path.join(output_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "test"), exist_ok=True)

    train_df.to_csv(os.path.join(output_dir, "train", "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test", "test.csv"), index=False)
    print(f"Saved train ({len(train_df)}) and test ({len(test_df)}) splits to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", type=str, default="/opt/ml/processing/input/synthetic_incidents.csv")
    parser.add_argument("--output-dir", type=str, default="/opt/ml/processing/output")
    args = parser.parse_args()
    preprocess(args.input_path, args.output_dir)
