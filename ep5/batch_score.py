from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

PRJ_ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"file://{PRJ_ROOT / 'mlruns'}"
MODEL_NAME = "smartphone_returns_rf"
DATA = PRJ_ROOT / "ep1" / "smartphone_returns.csv"
OUT_DIR = Path(__file__).parent / "artifacts"
OUT_DIR.mkdir(exist_ok=True)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ep5_batch_scoring")

# Load data (pretend this is fresh batch)
df = pd.read_csv(DATA)
X = df.drop(columns=["returned"])  # features

with mlflow.start_run(run_name="batch_score_production"):
    # Load production model via alias (preferred over stages in MLflow 3)
    model_uri = f"models:/{MODEL_NAME}@production"
    model = mlflow.sklearn.load_model(model_uri)

    # Score batch
    preds = model.predict(X)
    proba = None
    try:
        proba = model.predict_proba(X)[:, 1]
    except Exception:
        pass

    # Save predictions
    pred_df = pd.DataFrame({"prediction": preds})
    if proba is not None:
        pred_df["probability"] = proba
    pred_path = OUT_DIR / "predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    mlflow.log_artifact(str(pred_path))

    # Simple drift checks
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    drift_report = []
    # Use first 1000 rows as a pseudo reference window; rest as current
    ref = X.iloc[:1000]
    cur = X.iloc[1000:2000]

    for col in numeric_cols:
        ref_mean, ref_std = float(ref[col].mean()), float(ref[col].std())
        cur_mean, cur_std = float(cur[col].mean()), float(cur[col].std())
        delta_mean = cur_mean - ref_mean
        delta_std = cur_std - ref_std
        drift_report.append({
            "feature": col,
            "ref_mean": ref_mean,
            "cur_mean": cur_mean,
            "delta_mean": delta_mean,
            "ref_std": ref_std,
            "cur_std": cur_std,
            "delta_std": delta_std,
        })

    drift_df = pd.DataFrame(drift_report)
    drift_path = OUT_DIR / "drift_report.csv"
    drift_df.to_csv(drift_path, index=False)
    mlflow.log_artifact(str(drift_path))

    # Quick drift flag: any large relative mean shift
    flags = (abs(drift_df["delta_mean"]) > (0.2 * (drift_df["ref_std"].replace(0, np.nan))))
    drift_ratio = float(flags.fillna(False).mean())
    mlflow.log_metric("drift_ratio", drift_ratio)

    print({"logged_artifacts": [str(pred_path), str(drift_path)], "drift_ratio": drift_ratio})
