from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task


@dag(
    dag_id="aviation_etl_ml_pipeline",
    description="End-to-end Aviation DWH (Bronze/Silver/Gold), Data Quality, ML Training & Batch Inference",
    schedule="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "aviation_de",
        "retries": 1,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["aviation", "dwh", "etl", "mlops"],
)
def aviation_etl_ml_pipeline():
    @task
    def ingest_bronze() -> dict[str, Any]:
        from src.ingest import ingest_bronze as _run
        return _run()

    @task
    def validate_and_clean_silver(_prev: dict[str, Any]) -> dict[str, Any]:
        from src.validate_silver import validate_and_clean_silver as _run
        return _run()

    @task
    def build_star_schema_gold(_prev: dict[str, Any]) -> dict[str, Any]:
        from src.build_gold import build_star_schema_gold as _run
        return _run()

    @task
    def feature_engineering(_prev: dict[str, Any]) -> dict[str, Any]:
        from src.features import feature_engineering as _run
        return _run()

    @task
    def train_and_register_ml(_prev: dict[str, Any]) -> dict[str, Any]:
        from src.train_ml import train_and_register_ml as _run
        return _run()

    @task
    def batch_inference_to_gold(_prev: dict[str, Any]) -> dict[str, Any]:
        from src.batch_inference import batch_inference_to_gold as _run
        return _run()

    bronze_meta = ingest_bronze()
    silver_meta = validate_and_clean_silver(bronze_meta)
    gold_meta = build_star_schema_gold(silver_meta)
    feat_meta = feature_engineering(gold_meta)
    ml_meta = train_and_register_ml(feat_meta)
    batch_inference_to_gold(ml_meta)


aviation_dag = aviation_etl_ml_pipeline()
