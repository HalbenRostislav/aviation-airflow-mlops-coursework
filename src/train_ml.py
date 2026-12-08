from __future__ import annotations

import json
import time
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_samples,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    EXPERIMENT_CLASSIFICATION,
    EXPERIMENT_CLUSTERING,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
)
from src.db_utils import query_dataframe, truncate_and_copy


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.25, 0.70, 46):
        score = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 3))
    return best_thr


def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute classification metrics; PR-AUC is computed via sklearn.metrics.average_precision_score."""
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

    roc_idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 120), dtype=int)
    pr_idx = np.linspace(0, len(prec_curve) - 1, min(len(prec_curve), 120), dtype=int)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[roc_idx]],
            "tpr": [round(float(x), 4) for x in tpr[roc_idx]],
        },
        "pr_curve": {
            "recall": [round(float(x), 4) for x in rec_curve[pr_idx]],
            "precision": [round(float(x), 4) for x in prec_curve[pr_idx]],
        },
    }


def _train_classification() -> dict[str, Any]:
    feat_df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    schema_meta = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    num_cols: list[str] = schema_meta["numeric_features"]
    cat_cols: list[str] = schema_meta["categorical_features"]
    feature_cols = num_cols + cat_cols

    train_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
    val_df = feat_df[feat_df["split"] == "val"].reset_index(drop=True)
    test_df = feat_df[feat_df["split"] == "test"].reset_index(drop=True)

    X_train, y_train = train_df[feature_cols], train_df["is_delayed_15m"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["is_delayed_15m"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["is_delayed_15m"].to_numpy()

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = round(neg_count / max(pos_count, 1), 3)

    candidates = [
        (
            "LogisticRegression",
            [
                {"C": 0.1, "max_iter": 500, "class_weight": "balanced", "random_state": RANDOM_STATE},
                {"C": 1.0, "max_iter": 500, "class_weight": "balanced", "random_state": RANDOM_STATE},
            ],
            lambda p: LogisticRegression(**p),
        ),
        (
            "RandomForest",
            [
                {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 20, "class_weight": "balanced_subsample", "n_jobs": -1, "random_state": RANDOM_STATE},
                {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 10, "class_weight": "balanced_subsample", "n_jobs": -1, "random_state": RANDOM_STATE},
            ],
            lambda p: RandomForestClassifier(**p),
        ),
        (
            "XGBoost",
            [
                {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": scale_pos_weight, "eval_metric": "logloss", "n_jobs": -1, "random_state": RANDOM_STATE},
                {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": scale_pos_weight, "eval_metric": "logloss", "n_jobs": -1, "random_state": RANDOM_STATE},
                {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.10, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": scale_pos_weight, "eval_metric": "logloss", "n_jobs": -1, "random_state": RANDOM_STATE},
            ],
            lambda p: XGBClassifier(**p),
        ),
        (
            "LightGBM",
            [
                {"n_estimators": 350, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": scale_pos_weight, "n_jobs": -1, "random_state": RANDOM_STATE, "verbose": -1},
                {"n_estimators": 350, "num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 60, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": scale_pos_weight, "n_jobs": -1, "random_state": RANDOM_STATE, "verbose": -1},
                {"n_estimators": 350, "num_leaves": 31, "learning_rate": 0.10, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": scale_pos_weight, "n_jobs": -1, "random_state": RANDOM_STATE, "verbose": -1},
            ],
            lambda p: LGBMClassifier(**p),
        ),
    ]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_CLASSIFICATION)
    client = MlflowClient()

    # =========================================================================
    # PHASE A: Hyperparameter tuning, threshold optimization, and champion
    # selection strictly on validation split (April). X_test/y_test are NEVER
    # evaluated or logged inside this loop.
    # =========================================================================
    model_summaries: list[dict[str, Any]] = []
    champion_candidate: dict[str, Any] | None = None
    champion_pipeline: Pipeline | None = None
    champion_run_id: str | None = None

    for model_name, param_grid, builder in candidates:
        best_val_roc = -1.0
        best_entry: dict[str, Any] | None = None
        best_pipe: Pipeline | None = None
        best_run: str | None = None

        for idx, params in enumerate(param_grid, start=1):
            t_start = time.perf_counter()
            pipe = Pipeline([
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                ("clf", builder(params)),
            ])
            pipe.fit(X_train, y_train)
            train_sec = round(time.perf_counter() - t_start, 3)

            val_prob = pipe.predict_proba(X_val)[:, 1]
            opt_thr = _best_f1_threshold(y_val, val_prob)
            val_metrics_opt = _eval_binary(y_val, val_prob, opt_thr)
            val_metrics_05 = _eval_binary(y_val, val_prob, 0.50)

            run_name = f"{model_name}_cfg{idx}"
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.set_tag("evaluation_role", "validation_model_selection")
                mlflow.log_param("model_family", model_name)
                mlflow.log_param("opt_threshold_val", opt_thr)
                for pk, pv in params.items():
                    mlflow.log_param(pk, pv)
                mlflow.log_metrics({
                    "val_accuracy": val_metrics_opt["accuracy"],
                    "val_precision": val_metrics_opt["precision"],
                    "val_recall": val_metrics_opt["recall"],
                    "val_f1": val_metrics_opt["f1"],
                    "val_roc_auc": val_metrics_opt["roc_auc"],
                    "val_pr_auc": val_metrics_opt["pr_auc"],
                    "val_f1_thr05": val_metrics_05["f1"],
                    "train_time_sec": train_sec,
                })
                mlflow.sklearn.log_model(pipe, artifact_path="model")
                run_id = run.info.run_id

            if val_metrics_opt["roc_auc"] > best_val_roc:
                best_val_roc = val_metrics_opt["roc_auc"]
                best_pipe = pipe
                best_run = run_id
                best_entry = {
                    "model_name": model_name,
                    "best_params": params,
                    "mlflow_run_id": run_id,
                    "train_time_sec": train_sec,
                    "val_roc_auc": val_metrics_opt["roc_auc"],
                    "val_pr_auc": val_metrics_opt["pr_auc"],
                    "opt_threshold": opt_thr,
                    "val_metrics": val_metrics_opt,
                    "val_metrics_thr05": {
                        k: val_metrics_05[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
                    },
                }

        assert best_entry is not None and best_pipe is not None and best_run is not None
        model_summaries.append(best_entry)

        if champion_candidate is None or best_entry["val_roc_auc"] > champion_candidate["val_roc_auc"]:
            champion_candidate = best_entry
            champion_pipeline = best_pipe
            champion_run_id = best_run

    assert champion_candidate is not None and champion_pipeline is not None and champion_run_id is not None

    # Register locked champion in MLflow Model Registry BEFORE touching hold-out test set
    model_uri = f"runs:/{champion_run_id}/model"
    reg = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", reg.version)

    # =========================================================================
    # PHASE B: Single final hold-out test evaluation (May) strictly for the
    # locked champion model with its validation-frozen probability threshold.
    # =========================================================================
    champion_thr = float(champion_candidate["opt_threshold"])
    test_prob = champion_pipeline.predict_proba(X_test)[:, 1]
    final_test_metrics_opt = _eval_binary(y_test, test_prob, champion_thr)
    final_test_metrics_05 = _eval_binary(y_test, test_prob, 0.50)

    with mlflow.start_run(run_name=f"{champion_candidate['model_name']}_FINAL_HOLDOUT_TEST") as eval_run:
        mlflow.set_tag("evaluation_role", "single_final_holdout_test")
        mlflow.set_tag("champion_source_run_id", champion_run_id)
        mlflow.log_params({
            "champion_model": champion_candidate["model_name"],
            "registered_model_version": str(reg.version),
            "frozen_threshold_from_val": champion_thr,
            "pr_auc_metric": "sklearn.metrics.average_precision_score",
        })
        mlflow.log_metrics({
            "final_test_accuracy": final_test_metrics_opt["accuracy"],
            "final_test_precision": final_test_metrics_opt["precision"],
            "final_test_recall": final_test_metrics_opt["recall"],
            "final_test_f1": final_test_metrics_opt["f1"],
            "final_test_roc_auc": final_test_metrics_opt["roc_auc"],
            "final_test_pr_auc": final_test_metrics_opt["pr_auc"],
            "final_test_f1_thr05": final_test_metrics_05["f1"],
        })
        final_eval_run_id = eval_run.info.run_id

    # Extract top-20 feature importances from champion
    prep: ColumnTransformer = champion_pipeline.named_steps["prep"]
    clf = champion_pipeline.named_steps["clf"]
    feat_names = list(prep.get_feature_names_out())
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_.astype(float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0]).astype(float)
    else:
        importances = np.zeros(len(feat_names))

    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(20)
    )
    imp_df["feature_clean"] = imp_df["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    imp_df["importance_pct"] = (100.0 * imp_df["importance"] / max(importances.sum(), 1e-9)).round(2)

    ml_report = {
        "experiment_name": EXPERIMENT_CLASSIFICATION,
        "evaluation_protocol": "strict_chronological_val_selection_single_champion_holdout_test",
        "pr_auc_metric": "sklearn.metrics.average_precision_score",
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": str(reg.version),
        "champion_model": champion_candidate["model_name"],
        "champion_threshold": champion_thr,
        "champion_run_id": champion_run_id,
        "final_test_eval_run_id": final_eval_run_id,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "positive_rate": {
            "train": round(float(y_train.mean()), 4),
            "val": round(float(y_val.mean()), 4),
            "test": round(float(y_test.mean()), 4),
        },
        "models": model_summaries,
        "champion_final_test": {
            "model_name": champion_candidate["model_name"],
            "mlflow_run_id": final_eval_run_id,
            "test_metrics": final_test_metrics_opt,
            "test_metrics_thr05": {
                k: final_test_metrics_05[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
            },
        },
        "top_features": imp_df[["feature_clean", "importance", "importance_pct"]].to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "ml_metrics.json").write_text(json.dumps(ml_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return ml_report


def _train_clustering() -> dict[str, Any]:
    sql = """
    SELECT
        f.route_code,
        orig.iata_code AS origin_iata,
        dest.iata_code AS dest_iata,
        COUNT(*)::INT AS total_flights,
        ROUND(AVG(f.distance_miles)::NUMERIC, 2)::DOUBLE PRECISION AS avg_distance,
        ROUND(AVG(f.arr_delay_min)::NUMERIC, 3)::DOUBLE PRECISION AS avg_arr_delay,
        ROUND(AVG(f.is_delayed_15m)::NUMERIC, 4)::DOUBLE PRECISION AS delay_rate_15m,
        ROUND(COALESCE(STDDEV(f.arr_delay_min), 0.0)::NUMERIC, 3)::DOUBLE PRECISION AS delay_std,
        ROUND(AVG(CASE WHEN f.precip_in > 0.05 OR f.visib_miles < 5.0 OR f.wind_speed_mph > 20.0 THEN 1.0 ELSE 0.0 END)::NUMERIC, 4)::DOUBLE PRECISION AS pct_bad_weather
    FROM gold.fact_flights f
    JOIN gold.dim_airport orig ON orig.airport_sk = f.origin_airport_sk
    JOIN gold.dim_airport dest ON dest.airport_sk = f.dest_airport_sk
    GROUP BY f.route_code, orig.iata_code, dest.iata_code
    HAVING COUNT(*) >= 30
    ORDER BY total_flights DESC;
    """
    routes = query_dataframe(sql)
    feat_cols = ["total_flights", "avg_distance", "avg_arr_delay", "delay_rate_15m", "delay_std", "pct_bad_weather"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(routes[feat_cols].to_numpy(dtype=float))

    k_eval: list[dict[str, Any]] = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        k_eval.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
        })

    global_best_eval = max(k_eval, key=lambda x: x["silhouette"])
    # Operational trade-off: k=2 yields the global Silhouette maximum across k=2..8,
    # whereas k in {3, 4, 5} enables three actionable operational risk tiers (low/hub/high).
    candidate_evals = [e for e in k_eval if e["k"] in (3, 4, 5)]
    best_eval = max(candidate_evals, key=lambda x: x["silhouette"])
    best_k = int(best_eval["k"])

    final_km = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    cluster_ids = final_km.fit_predict(X_scaled)
    sil_vals = silhouette_samples(X_scaled, cluster_ids)

    routes["cluster_id"] = cluster_ids
    routes["silhouette_sample"] = np.round(sil_vals, 4)

    centroids = routes.groupby("cluster_id")[feat_cols].mean().reset_index()
    label_map: dict[int, str] = {}
    sorted_c = centroids.sort_values("delay_rate_15m").reset_index(drop=True)
    for pos, row in sorted_c.iterrows():
        cid = int(row["cluster_id"])
        if pos == 0:
            label_map[cid] = "Низькоризикові стабільні маршрути"
        elif pos == len(sorted_c) - 1:
            label_map[cid] = "Високоризикові проблемні маршрути"
        elif row["total_flights"] >= sorted_c["total_flights"].median():
            label_map[cid] = "Високотрафікові хабові маршрути"
        else:
            label_map[cid] = "Середньоризикові сезонно-чутливі маршрути"

    if len(set(label_map.values())) < len(label_map):
        names_pool = [
            "Низькоризикові стабільні маршрути",
            "Помірно-ризикові маршрути",
            "Високотрафікові хабові маршрути",
            "Високоризикові проблемні маршрути",
            "Критичні маршрути затримок",
        ]
        for idx_c, row in sorted_c.iterrows():
            label_map[int(row["cluster_id"])] = names_pool[idx_c]

    routes["cluster_label"] = routes["cluster_id"].map(label_map)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    routes["pca_1"] = np.round(coords[:, 0], 4)
    routes["pca_2"] = np.round(coords[:, 1], 4)

    db_cols = [
        "route_code", "origin_iata", "dest_iata", "total_flights", "avg_distance",
        "avg_arr_delay", "delay_rate_15m", "delay_std", "pct_bad_weather",
        "cluster_id", "cluster_label", "silhouette_sample",
    ]
    truncate_and_copy(routes[db_cols], "gold.dim_route_clusters", columns=db_cols, cascade=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_CLUSTERING)
    with mlflow.start_run(run_name=f"KMeans_k{best_k}"):
        mlflow.log_params({
            "algorithm": "KMeans",
            "selected_k": best_k,
            "global_best_silhouette_k": int(global_best_eval["k"]),
            "min_route_flights": 30,
        })
        mlflow.log_metrics({
            "silhouette_score": best_eval["silhouette"],
            "global_max_silhouette_score": global_best_eval["silhouette"],
            "davies_bouldin": best_eval["davies_bouldin"],
            "calinski_harabasz": best_eval["calinski_harabasz"],
            "routes_clustered": len(routes),
        })

    cluster_summary = (
        routes.groupby(["cluster_id", "cluster_label"], as_index=False)
        .agg(
            route_count=("route_code", "count"),
            avg_flights=("total_flights", "mean"),
            avg_distance=("avg_distance", "mean"),
            avg_arr_delay=("avg_arr_delay", "mean"),
            avg_delay_rate=("delay_rate_15m", "mean"),
            avg_bad_weather=("pct_bad_weather", "mean"),
        )
        .sort_values("avg_delay_rate")
        .round(4)
    )

    clust_report = {
        "routes_clustered": len(routes),
        "optimal_k": best_k,
        "global_best_silhouette_k": int(global_best_eval["k"]),
        "global_best_silhouette_score": global_best_eval["silhouette"],
        "selection_rationale": (
            f"k={global_best_eval['k']} achieves the global Silhouette maximum ({global_best_eval['silhouette']:.4f}) "
            f"over k=2..8; k={best_k} (Silhouette={best_eval['silhouette']:.4f}) is selected as an operational trade-off "
            "to distinguish low-risk regional, high-traffic hub, and high-risk long-haul route tiers."
        ),
        "best_metrics": best_eval,
        "k_evaluation": k_eval,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cluster_summary": cluster_summary.to_dict(orient="records"),
        "route_points": routes[["route_code", "cluster_id", "cluster_label", "pca_1", "pca_2", "delay_rate_15m", "total_flights"]].to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "clustering_metrics.json").write_text(json.dumps(clust_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return clust_report


def train_and_register_ml() -> dict[str, Any]:
    t0 = time.perf_counter()
    ml_report = _train_classification()
    clust_report = _train_clustering()
    return {
        "stage": "train_and_register_ml",
        "champion_model": ml_report["champion_model"],
        "registered_model_version": ml_report["registered_model_version"],
        "champion_final_test_roc_auc": ml_report["champion_final_test"]["test_metrics"]["roc_auc"],
        "champion_final_test_pr_auc": ml_report["champion_final_test"]["test_metrics"]["pr_auc"],
        "optimal_k": clust_report["optimal_k"],
        "silhouette": clust_report["best_metrics"]["silhouette"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


if __name__ == "__main__":
    print(train_and_register_ml())
