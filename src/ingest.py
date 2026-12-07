from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import rdata
import requests

from src.config import (
    ARTIFACTS_DIR,
    DATA_RAW_DIR,
    DATASET_BASE_URL,
    DATASET_FILES,
    MONTH_END,
    MONTH_START,
    SQL_DIR,
)
from src.db_utils import run_sql_file, truncate_and_copy


def _download_missing_files() -> dict[str, int]:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, int] = {}
    for fname in DATASET_FILES:
        dest = DATA_RAW_DIR / fname
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{DATASET_BASE_URL}/{fname}"
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        sizes[fname] = dest.stat().st_size
    return sizes


def _load_rda_dataframe(path: Path) -> pd.DataFrame:
    parsed = rdata.parser.parse_file(path)
    converted = rdata.conversion.convert(parsed)
    key = next(iter(converted.keys()))
    df = pd.DataFrame(converted[key]).reset_index(drop=True)
    return df


def _prepare_int_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    return out


def ingest_bronze() -> dict[str, Any]:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    file_sizes = _download_missing_files()

    run_sql_file(SQL_DIR / "01_create_schemas.sql")
    run_sql_file(SQL_DIR / "02_create_bronze_tables.sql")

    flights = _load_rda_dataframe(DATA_RAW_DIR / "flights.rda")
    flights = flights[flights["month"].between(MONTH_START, MONTH_END)].copy()
    if "time_hour" in flights.columns:
        flights["time_hour"] = flights["time_hour"].astype(str)
    flights = _prepare_int_cols(
        flights, ["year", "month", "day", "sched_dep_time", "sched_arr_time", "flight"]
    )

    weather = _load_rda_dataframe(DATA_RAW_DIR / "weather.rda")
    weather = weather[weather["month"].between(MONTH_START, MONTH_END)].copy()
    if "time_hour" in weather.columns:
        weather["time_hour"] = weather["time_hour"].astype(str)
    weather = _prepare_int_cols(weather, ["year", "month", "day", "hour"])

    airlines = _load_rda_dataframe(DATA_RAW_DIR / "airlines.rda")
    airports = _load_rda_dataframe(DATA_RAW_DIR / "airports.rda")
    planes = _load_rda_dataframe(DATA_RAW_DIR / "planes.rda")
    planes = _prepare_int_cols(planes, ["engines", "seats"])

    counts = {
        "bronze.raw_flights": truncate_and_copy(flights, "bronze.raw_flights"),
        "bronze.raw_weather": truncate_and_copy(weather, "bronze.raw_weather"),
        "bronze.raw_airlines": truncate_and_copy(airlines, "bronze.raw_airlines"),
        "bronze.raw_airports": truncate_and_copy(airports, "bronze.raw_airports"),
        "bronze.raw_planes": truncate_and_copy(planes, "bronze.raw_planes"),
    }

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "stage": "ingest_bronze",
        "month_window": [MONTH_START, MONTH_END],
        "downloaded_bytes": file_sizes,
        "row_counts": counts,
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    print(ingest_bronze())
