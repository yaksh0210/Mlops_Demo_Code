# Copyright (c) 2025
# Licensed under the MIT License.
"""
Registers a trained model into MLflow Model Registry if the deploy_flag is 1.
Also writes model_info.json with name:version for downstream steps.
"""

import argparse
from pathlib import Path
import os, json
import mlflow
import mlflow.sklearn

def parse_args():
    p = argparse.ArgumentParser("register")
    p.add_argument("--model_name", type=str, required=True, help="Registered model name")
    p.add_argument("--model_path", type=str, required=True, help="Model dir saved by train.py")
    p.add_argument("--evaluation_output", type=str, required=True, help="Dir containing deploy_flag")
    p.add_argument("--model_info_output_path", type=str, required=True, help="Dir to write model_info.json")
    return p.parse_args()

def main(args):
    deploy_flag_path = Path(args.evaluation_output) / "deploy_flag"
    if not deploy_flag_path.exists():
        raise FileNotFoundError(f"deploy_flag not found at {deploy_flag_path}")
    deploy_flag = int(deploy_flag_path.read_text().strip())

    mlflow.log_metric("deploy flag", int(deploy_flag))

    if deploy_flag == 1:
        print(f"Registering: {args.model_name}")
        model = mlflow.sklearn.load_model(args.model_path)
        mlflow.sklearn.log_model(model, args.model_name)

        run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/{args.model_name}"
        mlflow_model = mlflow.register_model(model_uri, args.model_name)
        model_version = mlflow_model.version

        outdir = Path(args.model_info_output_path)
        outdir.mkdir(parents=True, exist_ok=True)
        with open(outdir / "model_info.json", "w") as f:
            json.dump({"id": f"{args.model_name}:{model_version}"}, f)
        print(f"Registered as {args.model_name}:{model_version}")
    else:
        print("Model will not be registered (deploy_flag == 0).")

if __name__ == "__main__":
    mlflow.start_run()
    args = parse_args()
    print(args)
    main(args)
    mlflow.end_run()
