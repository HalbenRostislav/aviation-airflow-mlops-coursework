from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task


@dag(
    dag_id="aviation_silver_benchmark",
    description="Isolated Bronze -> Silver benchmark DAG (all 5 tables + Pandera DQ)",
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "aviation_de",
        "retries": 1,
        "retry_delay": timedelta(seconds=5),
    },
    tags=["aviation", "benchmark"],
)
def aviation_silver_benchmark():
    @task
    def bronze_to_silver_airflow() -> dict[str, Any]:
        from src.config import ARTIFACTS_DIR
        from src.silver_core import run_bronze_to_silver_core

        return run_bronze_to_silver_core(
            target_schema="bench_airflow",
            report_path=ARTIFACTS_DIR / "bench_dq_airflow.json",
            bench_tool="airflow",
        )

    bronze_to_silver_airflow()


bench_airflow_dag = aviation_silver_benchmark()
