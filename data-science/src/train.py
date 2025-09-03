# Copyright (c) 2025
# Licensed under the MIT License.
"""
Trains an SVR regression model with a preprocessing pipeline and saves it with MLflow.
- Reads train parquet and metadata.json (feature list + cat/num columns).
- Pipeline: ColumnTransformer(OneHotEncoder for categoricals, StandardScaler for numerics) -> SVR
- Logs params/metrics/artifacts and saves the trained model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from matplotlib import pyplot as plt

def parse_args():
    p = argparse.ArgumentParser("train")
    p.add_argument("--train_data", type=str, required=True, help="Dir containing train.parquet")
    p.add_argument("--metadata_input", type=str, required=True, help="Dir containing metadata.json")
    p.add_argument("--model_output", type=str, required=True, help="Dir to save the MLflow model")
    # SVR hyperparameters
    p.add_argument("--regressor__C", type=float, default=1.0)
    p.add_argument("--regressor__epsilon", type=float, default=0.1)
    p.add_argument("--regressor__kernel", type=str, default="rbf")
    return p.parse_args()

def main(args):
    train = pd.read_parquet(Path(args.train_data) / "train.parquet")
    meta = json.load(open(Path(args.metadata_input) / "metadata.json"))
    target_col = meta["target_col"]
    feature_cols = meta["feature_cols"]
    cat_cols = meta["categorical_cols"]
    num_cols = meta["numeric_cols"]

    y_train = train[target_col]
    X_train = train[feature_cols]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )

    svr = SVR(C=args.regressor__C, epsilon=args.regressor__epsilon, kernel=args.regressor__kernel)

    pipe = Pipeline(steps=[("preprocess", pre), ("regressor", svr)])

    # Log params
    mlflow.log_param("model", "SVR")
    mlflow.log_param("kernel", args.regressor__kernel)
    mlflow.log_param("C", args.regressor__C)
    mlflow.log_param("epsilon", args.regressor__epsilon)
    mlflow.log_param("cat_cols", ",".join(cat_cols))
    mlflow.log_param("num_cols", ",".join(num_cols))

    # Fit
    pipe.fit(X_train, y_train)

    # Train metrics
    yhat = pipe.predict(X_train)
    r2 = r2_score(y_train, yhat)
    mse = mean_squared_error(y_train, yhat)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_train, yhat)

    mlflow.log_metric("train r2", float(r2))
    mlflow.log_metric("train mse", float(mse))
    mlflow.log_metric("train rmse", float(rmse))
    mlflow.log_metric("train mae", float(mae))

    # Plot
    plt.figure()
    plt.scatter(y_train, yhat)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("SVR Train Predictions vs Actual")
    plt.savefig("train_predictions.png")
    mlflow.log_artifact("train_predictions.png")

    # Save model
    Path(args.model_output).mkdir(parents=True, exist_ok=True)
    mlflow.sklearn.save_model(pipe, path=args.model_output)

if __name__ == "__main__":
    mlflow.start_run()
    args = parse_args()
    print(f"Train data dir: {args.train_data}")
    print(f"Metadata: {args.metadata_input}")
    print(f"Model output: {args.model_output}")
    main(args)
    mlflow.end_run()