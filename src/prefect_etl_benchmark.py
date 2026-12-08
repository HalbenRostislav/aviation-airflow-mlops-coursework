from __future__ import annotations

from typing import Any

from prefect import flow, task

from src.config import ARTIFACTS_DIR
from src.silver_core import run_bronze_to_silver_core


@task(name="bronze_to_silver_prefect", retries=1, retry_delay_seconds=5)
def bronze_to_silver_task() -> dict[str, Any]:
    return run_bronze_to_silver_core(
        target_schema="bench_prefect",
        report_path=ARTIFACTS_DIR / "bench_dq_prefect.json",
        bench_tool="prefect",
    )


@flow(name="aviation_silver_benchmark_prefect")
def prefect_bronze_to_silver() -> dict[str, Any]:
    return bronze_to_silver_task()


# --- BENCHMARK CLI ---
if __name__ == "__main__":
    import os

    os.environ.setdefault("PREFECT_LOGGING_LEVEL", "WARNING")
    prefect_bronze_to_silver()
