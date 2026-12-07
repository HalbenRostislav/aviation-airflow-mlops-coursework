from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path

import pandas as pd
from prefect import flow, task

from src.db_utils import get_connection, query_dataframe, truncate_and_copy
from src.silver_core import clean_and_validate_datasets

BENCH_TMP = Path("/tmp/bench_prefect")
TARGET_TABLE = "silver.flights_clean_bench_prefect"


@task(name="extract_bronze_prefect", retries=1, retry_delay_seconds=5)
def extract_bronze_task() -> str:
    BENCH_TMP.mkdir(parents=True, exist_ok=True)
    for name, sql in [
        ("flights", "SELECT * FROM bronze.raw_flights;"),
        ("weather", "SELECT * FROM bronze.raw_weather;"),
        ("airlines", "SELECT * FROM bronze.raw_airlines;"),
        ("airports", "SELECT * FROM bronze.raw_airports;"),
        ("planes", "SELECT * FROM bronze.raw_planes;"),
    ]:
        query_dataframe(sql).to_parquet(BENCH_TMP / f"{name}.parquet", index=False)
    return str(BENCH_TMP)


@task(name="clean_validate_silver_prefect", retries=1, retry_delay_seconds=5)
def clean_validate_task(raw_dir: str) -> str:
    p = Path(raw_dir)
    cleaned, _ = clean_and_validate_datasets(
        raw_flights=pd.read_parquet(p / "flights.parquet"),
        raw_weather=pd.read_parquet(p / "weather.parquet"),
        raw_airlines=pd.read_parquet(p / "airlines.parquet"),
        raw_airports=pd.read_parquet(p / "airports.parquet"),
        raw_planes=pd.read_parquet(p / "planes.parquet"),
    )
    out_path = p / "flights_clean.parquet"
    cleaned["flights_clean"].to_parquet(out_path, index=False)
    return str(out_path)


@task(name="load_silver_prefect", retries=1, retry_delay_seconds=5)
def load_silver_task(clean_path: str) -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {TARGET_TABLE} (LIKE silver.flights_clean INCLUDING ALL);"
            )
        conn.commit()
    df = pd.read_parquet(clean_path)
    return truncate_and_copy(df, TARGET_TABLE)


@flow(name="aviation_bronze_to_silver_prefect")
def prefect_bronze_to_silver() -> int:
    raw_dir = extract_bronze_task()
    clean_path = clean_validate_task(raw_dir)
    return load_silver_task(clean_path)


if __name__ == "__main__":
    os.environ.setdefault("PREFECT_LOGGING_LEVEL", "WARNING")
    t0 = time.perf_counter()
    rows = prefect_bronze_to_silver()
    elapsed = round(time.perf_counter() - t0, 3)
    peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    print(f"BENCH_RESULT|prefect|{rows}|{elapsed}|{peak_mb}", flush=True)
