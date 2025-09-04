# Copyright (c) 2025
# Licensed under the MIT License.
"""
Evaluates trained model on test set, logs metrics/artifacts, and computes a deploy flag by
comparing R2 with existing registered versions of the same model (if any).
Also writes predictions.csv and score.txt into the evaluation output dir.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

def parse_args():
    p = argparse.ArgumentParser("evaluate")
    p.add_argument("--model_name", type=str, required=True, help="Registered model name to compare against")
    p.add_argument("--model_input", type=str, required=True, help="Path of input model dir saved by train.py")
    p.add_argument("--test_data", type=str, required=True, help="Dir containing test.parquet")
    p.add_argument("--metadata_input", type=str, required=True, help="Dir containing metadata.json")
    p.add_argument("--evaluation_output", type=str, required=True, help="Dir to write predictions/metrics")
    p.add_argument("--runner", type=str, default="CloudRunner", help="CloudRunner or LocalRunner")
    return p.parse_args()

def model_evaluation(X_test, y_test, model, evaluation_output):
    yhat = model.predict(X_test)

    # Save detailed predictions
    output = X_test.copy()
    output["actual"] = y_test
    output["predicted"] = yhat
    Path(evaluation_output).mkdir(parents=True, exist_ok=True)
    output.to_csv(Path(evaluation_output) / "predictions.csv", index=False)

    # Metrics
    r2 = r2_score(y_test, yhat)
    mse = mean_squared_error(y_test, yhat)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, yhat)

    # Write score report
    with open(Path(evaluation_output) / "score.txt", "w") as f:
        f.write("Evaluation Metrics\n")
        f.write(f"R2: {r2:.4f}\n")
        f.write(f"MSE: {mse:.4f}\n")
        f.write(f"RMSE: {rmse:.4f}\n")
        f.write(f"MAE: {mae:.4f}\n")

    # Log metrics
    mlflow.log_metric("test r2", float(r2))
    mlflow.log_metric("test mse", float(mse))
    mlflow.log_metric("test rmse", float(rmse))
    mlflow.log_metric("test mae", float(mae))

    # Plot
    plt.figure()
    plt.scatter(y_test, yhat)
    lims = [min(y_test.min(), yhat.min()), max(y_test.max(), yhat.max())]
    plt.plot(lims, lims)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Test Predictions vs Actual")
    plt.savefig("predictions.png")
    mlflow.log_artifact("predictions.png")

    return yhat, r2

def model_promotion(model_name, evaluation_output, X_test, y_test, yhat, score):
    scores = {}
    predictions = {}
    client = MlflowClient()

    for mv in client.search_model_versions(f"name='{model_name}'"):
        v = mv.version
        mdl = mlflow.pyfunc.load_model(model_uri=f"models:/{model_name}/{v}")
        yh = mdl.predict(X_test)
        predictions[f"{model_name}:{v}"] = yh
        scores[f"{model_name}:{v}"] = r2_score(y_test, yh)

    if scores:
        deploy_flag = 1 if score >= max(scores.values()) else 0
    else:
        deploy_flag = 1

    with open(Path(evaluation_output) / "deploy_flag", "w") as f:
        f.write(str(int(deploy_flag)))

    # Comparison bar plot
    scores_plot = dict(scores)
    scores_plot["current model"] = score
    df_scores = pd.DataFrame(scores_plot, index=["r2 score"])
    ax = df_scores.plot(kind="bar", figsize=(12, 6))
    fig = ax.get_figure()
    fig.savefig(Path(evaluation_output) / "perf_comparison.png")
    mlflow.log_metric("deploy flag", bool(deploy_flag))
    mlflow.log_artifact(str(Path(evaluation_output) / "perf_comparison.png"))
    return predictions, deploy_flag

def main(args):
    test = pd.read_parquet(Path(args.test_data) / "test.parquet")
    meta = json.load(open(Path(args.metadata_input) / "metadata.json"))
    target_col = meta["target_col"]
    feature_cols = meta["feature_cols"]

    y_test = test[target_col]
    X_test = test[feature_cols]

    model = mlflow.sklearn.load_model(args.model_input)

    yhat, score = model_evaluation(X_test, y_test, model, args.evaluation_output)

    if args.runner == "CloudRunner" or args.runner=="LocalRunner":
        model_promotion(args.model_name, args.evaluation_output, X_test, y_test, yhat, score)

if __name__ == "__main__":
    mlflow.start_run()
    args = parse_args()
    print(f"Model name: {args.model_name}")
    print(f"Model input: {args.model_input}")
    print(f"Test data dir: {args.test_data}")
    print(f"Evaluation output: {args.evaluation_output}")
    main(args)
    mlflow.end_run()
