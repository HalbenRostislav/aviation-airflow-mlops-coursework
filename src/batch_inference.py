from __future__ import annotations

import json
import time
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import ARTIFACTS_DIR, MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME
from src.db_utils import query_dataframe, truncate_and_copy


def batch_inference_to_gold() -> dict[str, Any]:
    t0 = time.perf_counter()
    ml_metrics = json.loads((ARTIFACTS_DIR / "ml_metrics.json").read_text(encoding="utf-8"))
    schema_meta = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    threshold = float(ml_metrics["champion_threshold"])
    feature_cols = schema_meta["numeric_features"] + schema_meta["categorical_features"]

    feat_df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    test_df = feat_df[feat_df["split"] == "test"].reset_index(drop=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")

    probs = model.predict_proba(test_df[feature_cols])[:, 1]
    preds = (probs >= threshold).astype(int)
    risk_tier = np.where(probs < 0.30, "Низький", np.where(probs < 0.60, "Середній", "Високий"))

    out_df = pd.DataFrame({
        "flight_sk": test_df["flight_sk"].astype(int),
        "model_name": f"{REGISTERED_MODEL_NAME} ({ml_metrics['champion_model']})",
        "model_version": str(mv.version),
        "predicted_prob": np.round(probs, 5),
        "predicted_delay_15m": preds,
        "actual_delay_15m": test_df["is_delayed_15m"].astype(int),
        "risk_tier": risk_tier,
    })

    cols = [
        "flight_sk", "model_name", "model_version",
        "predicted_prob", "predicted_delay_15m", "actual_delay_15m", "risk_tier",
    ]
    loaded_rows = truncate_and_copy(out_df, "gold.ml_flight_predictions", columns=cols)

    # Update db_stats.json with final gold table counts and risk distribution
    stats_path = ARTIFACTS_DIR / "db_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for tbl in ["gold.dim_route_clusters", "gold.ml_flight_predictions"]:
        cnt = int(query_dataframe(f"SELECT COUNT(*)::BIGINT AS n FROM {tbl};")["n"].iloc[0])
        stats["table_counts"][tbl] = cnt

    tier_dist = out_df["risk_tier"].value_counts().to_dict()
    stats["inference_summary"] = {
        "model_name": f"{REGISTERED_MODEL_NAME}@champion",
        "model_version": str(mv.version),
        "predicted_rows": loaded_rows,
        "threshold": threshold,
        "risk_tier_counts": {k: int(v) for k, v in tier_dist.items()},
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "stage": "batch_inference_to_gold",
        "model_version": str(mv.version),
        "predicted_rows": loaded_rows,
        "risk_tier_counts": stats["inference_summary"]["risk_tier_counts"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


if __name__ == "__main__":
    print(batch_inference_to_gold())
