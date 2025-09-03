# Copyright (c) 2025
# Licensed under the MIT License.
"""
Prepares raw 'coffee' data and writes train/val/test parquet files + metadata.
- Reads CSV with a datetime column named 'datetime' and target column 'money'.
- Extracts time features, encodes categoricals later via sklearn Pipeline (in train.py).
- Saves feature column list to metadata JSON for use by train/evaluate/score.
"""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import mlflow

TARGET_COL = "money"
DATETIME_COL = "datetime"
DROP_COLS = ["date", "datetime", "card"]  # dropped if present

def parse_args():
    p = argparse.ArgumentParser("prep")
    p.add_argument("--raw_data", type=str, required=True, help="Path to raw CSV (index.csv)")
    p.add_argument("--train_data", type=str, required=True, help="Dir to write train parquet")
    p.add_argument("--val_data", type=str, required=True, help="Dir to write val parquet")
    p.add_argument("--test_data", type=str, required=True, help="Dir to write test parquet")
    p.add_argument("--metadata_output", type=str, required=True, help="Dir to write metadata.json")
    return p.parse_args()

def main(args):
    df = pd.read_csv(Path(args.raw_data))

    # basic checks
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' in data.")
    if DATETIME_COL not in df.columns:
        raise ValueError(f"Expected datetime column '{DATETIME_COL}' in data.")

    # Parse datetime and extract features
    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df["year"] = df[DATETIME_COL].dt.year
    df["month"] = df[DATETIME_COL].dt.month
    df["day"] = df[DATETIME_COL].dt.day
    df["hour"] = df[DATETIME_COL].dt.hour
    df["minute"] = df[DATETIME_COL].dt.minute
    df["second"] = df[DATETIME_COL].dt.second

    # Drop unused columns if present
    drop_cols = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Feature/target split
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    # Identify categorical columns (object or category dtype)
    cat_cols = [c for c in feature_cols if str(df[c].dtype) in ("object", "category")]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # Train/val/test split using random mask (70/15/15)
    rng = np.random.RandomState(42)
    r = rng.rand(len(df))
    m_train = r < 0.70
    m_val = (r >= 0.70) & (r < 0.85)
    m_test = r >= 0.85

    train = df.loc[m_train].reset_index(drop=True)
    val = df.loc[m_val].reset_index(drop=True)
    test = df.loc[m_test].reset_index(drop=True)

    # Log sizes
    mlflow.log_metric("train size", int(train.shape[0]))
    mlflow.log_metric("val size", int(val.shape[0]))
    mlflow.log_metric("test size", int(test.shape[0]))

    # Save parquet
    Path(args.train_data).mkdir(parents=True, exist_ok=True)
    Path(args.val_data).mkdir(parents=True, exist_ok=True)
    Path(args.test_data).mkdir(parents=True, exist_ok=True)

    train.to_parquet(Path(args.train_data) / "train.parquet", index=False)
    val.to_parquet(Path(args.val_data) / "val.parquet", index=False)
    test.to_parquet(Path(args.test_data) / "test.parquet", index=False)

    # Save metadata
    meta = {
        "target_col": TARGET_COL,
        "feature_cols": feature_cols,
        "categorical_cols": cat_cols,
        "numeric_cols": num_cols,
    }
    Path(args.metadata_output).mkdir(parents=True, exist_ok=True)
    with open(Path(args.metadata_output) / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    mlflow.start_run()
    args = parse_args()
    print(f"Raw data: {args.raw_data}")
    print(f"Writing train to: {args.train_data}")
    print(f"Writing val to: {args.val_data}")
    print(f"Writing test to: {args.test_data}")
    print(f"Writing metadata to: {args.metadata_output}")
    main(args)
    mlflow.end_run()