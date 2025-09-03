# Copyright (c) 2025
# Licensed under the MIT License.
"""
Loads a saved/registered model and scores JSON input.
Supports two JSON formats:
1) Column-oriented objects: {"input_data": [ {"col1": v, "col2": v2, ...}, ... ]}
2) Row arrays: {"input_data": [[v1, v2, ...], ...]}  -> uses feature order from metadata.json
"""

import argparse, json
from pathlib import Path
import pandas as pd
import mlflow

def parse_args():
    p = argparse.ArgumentParser("score")
    p.add_argument("--model_uri", type=str, required=True, help="MLflow model URI (e.g., models:/name/Production or path dir)")
    p.add_argument("--metadata_input", type=str, required=True, help="Dir containing metadata.json for feature order")
    p.add_argument("--request_json", type=str, required=True, help="Path to request JSON file")
    p.add_argument("--predictions_output", type=str, required=False, help="Optional path to save predictions CSV")
    return p.parse_args()

def main(args):
    meta = json.load(open(Path(args.metadata_input) / "metadata.json"))
    feature_cols = meta["feature_cols"]

    model = mlflow.pyfunc.load_model(args.model_uri)

    req = json.load(open(args.request_json))
    data = req.get("input_data", [])
    if len(data) == 0:
        raise ValueError("input_data is empty")

    # Detect format
    if isinstance(data[0], dict):
        df = pd.DataFrame(data)
        # Reorder/limit to known features
        df = df[feature_cols]
    else:
        # assume list of lists with feature order = feature_cols
        df = pd.DataFrame(data, columns=feature_cols)

    preds = model.predict(df)

    out_df = df.copy()
    out_df["prediction"] = preds

    if args.predictions_output:
        Path(args.predictions_output).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.predictions_output, index=False)

    print(out_df.to_csv(index=False))

if __name__ == "__main__":
    args = parse_args()
    main(args)
