from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera as _pa_pkg
try:
    import pandera.pandas as pa
    from pandera.pandas import Check, Column, DataFrameSchema
except ImportError:
    import pandera as pa
    from pandera import Check, Column, DataFrameSchema

from src.config import ARTIFACTS_DIR, SQL_DIR, TRAIN_END_MONTH
from src.db_utils import get_connection, query_dataframe, run_sql_file, truncate_and_copy

SILVER_TABLE_NAMES = (
    "flights_clean",
    "weather_clean",
    "airlines_clean",
    "airports_clean",
    "planes_clean",
)

# Physical meteorological fallback defaults used ONLY if the very first timestamp (t=0) of a station is NaN.
_WEATHER_PHYSICAL_FALLBACK: dict[str, float] = {
    "temp": 40.0,
    "dewp": 30.0,
    "humid": 70.0,
    "wind_speed": 8.0,
    "pressure": 1013.25,
    "visib": 10.0,
}

FLIGHTS_SCHEMA = DataFrameSchema(
    columns={
        "flight_key": Column(str, checks=[Check.str_length(min_value=8)], unique=True, nullable=False),
        "year": Column(int, checks=[Check.equal_to(2023)], nullable=False),
        "month": Column(int, checks=[Check.in_range(1, 5)], nullable=False),
        "day": Column(int, checks=[Check.in_range(1, 31)], nullable=False),
        "dep_time": Column(int, checks=[Check.in_range(0, 2400)], nullable=False),
        "sched_dep_time": Column(int, checks=[Check.in_range(0, 2400)], nullable=False),
        "dep_delay": Column(float, checks=[Check.in_range(-120.0, 1440.0)], nullable=False),
        "arr_time": Column(int, checks=[Check.in_range(0, 2400)], nullable=False),
        "sched_arr_time": Column(int, checks=[Check.in_range(0, 2400)], nullable=False),
        "arr_delay": Column(float, checks=[Check.in_range(-120.0, 1440.0)], nullable=False),
        "carrier": Column(str, checks=[Check.str_length(min_value=2, max_value=3)], nullable=False),
        "flight": Column(int, checks=[Check.greater_than(0)], nullable=False),
        "tailnum": Column(str, checks=[Check.str_length(min_value=2)], nullable=False),
        "origin": Column(str, checks=[Check.isin(["EWR", "JFK", "LGA"])], nullable=False),
        "dest": Column(str, checks=[Check.str_length(min_value=3, max_value=3)], nullable=False),
        "air_time": Column(float, checks=[Check.greater_than(0.0)], nullable=False),
        "distance": Column(float, checks=[Check.greater_than(0.0)], nullable=False),
        "hour": Column(int, checks=[Check.in_range(0, 23)], nullable=False),
        "minute": Column(int, checks=[Check.in_range(0, 59)], nullable=False),
    },
    strict=False,
)

WEATHER_SCHEMA = DataFrameSchema(
    columns={
        "origin": Column(str, checks=[Check.isin(["EWR", "JFK", "LGA"])], nullable=False),
        "year": Column(int, checks=[Check.equal_to(2023)], nullable=False),
        "month": Column(int, checks=[Check.in_range(1, 5)], nullable=False),
        "day": Column(int, checks=[Check.in_range(1, 31)], nullable=False),
        "hour": Column(int, checks=[Check.in_range(0, 23)], nullable=False),
        "temp": Column(float, checks=[Check.in_range(-40.0, 130.0)], nullable=False),
        "dewp": Column(float, checks=[Check.in_range(-50.0, 100.0)], nullable=False),
        "humid": Column(float, checks=[Check.in_range(0.0, 100.0)], nullable=False),
        "wind_speed": Column(float, checks=[Check.in_range(0.0, 100.0)], nullable=False),
        "precip": Column(float, checks=[Check.greater_than_or_equal_to(0.0)], nullable=False),
        "pressure": Column(float, checks=[Check.in_range(900.0, 1080.0)], nullable=False),
        "visib": Column(float, checks=[Check.in_range(0.0, 20.0)], nullable=False),
    },
    strict=False,
)


def _causal_impute_weather(w: pd.DataFrame, train_end_month: int = TRAIN_END_MONTH) -> tuple[pd.DataFrame, dict[str, int]]:
    """Impute missing NOAA ASOS measurements strictly causally (zero future or val/test leakage).

    Strategy:
      1. Sort chronologically per station (origin, year, month, day, hour).
      2. Forward-fill up to 6 prior consecutive hours per station (strictly causal t-1..t-6h).
      3. For remaining NaNs in train (month <= train_end_month): strictly past expanding median
         per station (shifted by 1 step), with physical default only if t=0 itself is missing.
      4. For remaining NaNs in val/test (month > train_end_month): train-only (origin, hour) median,
         falling back to train-only origin median, then global train median.
    """
    out = w.sort_values(["origin", "year", "month", "day", "hour"]).reset_index(drop=True)
    out["precip"] = out["precip"].fillna(0.0).clip(lower=0.0)
    out["wind_speed"] = out["wind_speed"].clip(lower=0.0, upper=100.0)

    train_mask = out["month"] <= train_end_month
    t0_default_fills: dict[str, int] = {}

    for col in ["temp", "dewp", "humid", "wind_speed", "pressure", "visib"]:
        # Tier 1: causal carry-forward within each airport station (up to 6 hours back)
        out[col] = out.groupby("origin")[col].ffill(limit=6)

        # Tier 2 (train): strictly past expanding median per station (never uses current or future rows)
        train_idx = out.index[train_mask]
        if out.loc[train_idx, col].isna().any():
            past_exp_med = (
                out.loc[train_idx]
                .groupby("origin")[col]
                .transform(lambda s: s.expanding(min_periods=1).median().shift(1))
            )
            out.loc[train_idx, col] = out.loc[train_idx, col].fillna(past_exp_med)
            still_na = int(out.loc[train_idx, col].isna().sum())
            t0_default_fills[col] = still_na
            if still_na > 0:
                out.loc[train_idx, col] = out.loc[train_idx, col].fillna(_WEATHER_PHYSICAL_FALLBACK[col])
        else:
            t0_default_fills[col] = 0

        # Tier 3 (val/test): strictly train-fitted (origin, hour) -> origin -> global train median
        post_idx = out.index[~train_mask]
        if len(post_idx) > 0 and out.loc[post_idx, col].isna().any():
            train_slice = out.loc[train_mask]
            oh_med = train_slice.groupby(["origin", "hour"])[col].median()
            orig_med = train_slice.groupby("origin")[col].median()
            glob_med = float(train_slice[col].median())

            post_keys = pd.MultiIndex.from_arrays([out.loc[post_idx, "origin"], out.loc[post_idx, "hour"]])
            fill_oh = pd.Series(oh_med.reindex(post_keys).to_numpy(), index=post_idx)
            fill_orig = out.loc[post_idx, "origin"].map(orig_med)
            out.loc[post_idx, col] = (
                out.loc[post_idx, col].fillna(fill_oh).fillna(fill_orig).fillna(glob_med)
            )

    return out, t0_default_fills


def clean_and_validate_datasets(
    raw_flights: pd.DataFrame,
    raw_weather: pd.DataFrame,
    raw_airlines: pd.DataFrame,
    raw_airports: pd.DataFrame,
    raw_planes: pd.DataFrame,
    train_end_month: int = TRAIN_END_MONTH,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Clean raw Bronze tables with causal weather imputation, validate via Pandera, and build a DQ report."""
    total_raw_flights = len(raw_flights)
    null_cols = ["dep_time", "dep_delay", "arr_time", "arr_delay", "tailnum", "air_time"]
    nulls_before = {c: int(raw_flights[c].isna().sum()) for c in null_cols}

    # 1. Remove cancelled / incomplete flight records
    cancelled_mask = (
        raw_flights["dep_time"].isna()
        | raw_flights["arr_time"].isna()
        | raw_flights["dep_delay"].isna()
        | raw_flights["arr_delay"].isna()
        | raw_flights["air_time"].isna()
    )
    dropped_cancelled = int(cancelled_mask.sum())
    df = raw_flights[~cancelled_mask].copy()

    # Fill missing tailnum cleanly if rare
    df["tailnum"] = df["tailnum"].fillna("UNKNOWN").astype(str).str.strip()
    df.loc[df["tailnum"] == "", "tailnum"] = "UNKNOWN"

    # 2. Remove anomalous ranges
    valid_mask = (
        df["arr_delay"].between(-120.0, 1440.0)
        & df["dep_delay"].between(-120.0, 1440.0)
        & (df["distance"] > 0.0)
        & (df["air_time"] > 0.0)
        & df["hour"].between(0, 23)
        & df["minute"].between(0, 59)
    )
    dropped_outliers = int((~valid_mask).sum())
    df = df[valid_mask].copy()

    # 3. Deterministic key and deduplication
    for ic in ["year", "month", "day", "dep_time", "sched_dep_time", "arr_time", "sched_arr_time", "flight", "hour", "minute"]:
        df[ic] = df[ic].astype(int)
    for fc in ["dep_delay", "arr_delay", "air_time", "distance"]:
        df[fc] = df[fc].astype(float)

    df["flight_key"] = (
        df["year"].astype(str)
        + "-"
        + df["month"].astype(str).str.zfill(2)
        + "-"
        + df["day"].astype(str).str.zfill(2)
        + "_"
        + df["carrier"].astype(str)
        + df["flight"].astype(str)
        + "_"
        + df["origin"].astype(str)
        + "-"
        + df["dest"].astype(str)
        + "_"
        + df["sched_dep_time"].astype(str).str.zfill(4)
    )
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["flight_key"]).reset_index(drop=True)
    dropped_duplicates = before_dedup - len(df)

    df["flight_date"] = pd.to_datetime(df[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")

    silver_flight_cols = [
        "flight_key", "year", "month", "day", "flight_date",
        "dep_time", "sched_dep_time", "dep_delay",
        "arr_time", "sched_arr_time", "arr_delay",
        "carrier", "flight", "tailnum", "origin", "dest",
        "air_time", "distance", "hour", "minute",
    ]
    flights_clean = df[silver_flight_cols].copy()

    # 4. Clean weather with strictly causal, train-safe imputation
    w = raw_weather.copy()
    for ic in ["year", "month", "day", "hour"]:
        w[ic] = w[ic].astype(int)
    w = w.drop_duplicates(subset=["origin", "year", "month", "day", "hour"]).reset_index(drop=True)

    weather_nulls_before = {
        c: int(w[c].isna().sum()) for c in ["temp", "dewp", "humid", "wind_speed", "precip", "pressure", "visib"]
    }
    w, t0_default_fills = _causal_impute_weather(w, train_end_month=train_end_month)

    silver_weather_cols = [
        "origin", "year", "month", "day", "hour",
        "temp", "dewp", "humid", "wind_dir", "wind_speed", "precip", "pressure", "visib",
    ]
    weather_clean = w[silver_weather_cols].copy()

    # 5. Clean dimensions (airlines, airports, planes)
    airlines_clean = raw_airlines.drop_duplicates(subset=["carrier"])[["carrier", "name"]].copy()
    missing_carriers = set(flights_clean["carrier"].unique()) - set(airlines_clean["carrier"].unique())
    if missing_carriers:
        extra_c = pd.DataFrame([{"carrier": c, "name": f"Carrier {c}"} for c in sorted(missing_carriers)])
        airlines_clean = pd.concat([airlines_clean, extra_c], ignore_index=True)

    airports_clean = raw_airports.drop_duplicates(subset=["faa"])[
        ["faa", "name", "lat", "lon", "alt", "tz", "dst", "tzone"]
    ].copy()
    used_iata = set(flights_clean["origin"].unique()) | set(flights_clean["dest"].unique())
    missing_airports = used_iata - set(airports_clean["faa"].unique())
    if missing_airports:
        extra_a = pd.DataFrame([
            {
                "faa": code,
                "name": f"Airport {code}",
                "lat": np.nan,
                "lon": np.nan,
                "alt": np.nan,
                "tz": -5.0,
                "dst": "A",
                "tzone": "America/New_York",
            }
            for code in sorted(missing_airports)
        ])
        airports_clean = pd.concat([airports_clean, extra_a], ignore_index=True)

    planes_clean = raw_planes.drop_duplicates(subset=["tailnum"])[
        ["tailnum", "year", "type", "manufacturer", "model", "engines", "seats", "engine"]
    ].copy()
    planes_clean["year"] = pd.to_numeric(planes_clean["year"], errors="coerce").astype("Int64")
    planes_clean["engines"] = pd.to_numeric(planes_clean["engines"], errors="coerce").astype("Int64")
    planes_clean["seats"] = pd.to_numeric(planes_clean["seats"], errors="coerce").astype("Int64")

    # 6. Pandera validation
    FLIGHTS_SCHEMA.validate(flights_clean, lazy=True)
    WEATHER_SCHEMA.validate(weather_clean, lazy=True)

    nulls_after = {c: int(flights_clean[c].isna().sum()) for c in null_cols}
    pandera_checks = [
        {"table": "silver.flights_clean", "check": "flight_key: unique & non-null", "rows_checked": len(flights_clean), "status": "PASSED"},
        {"table": "silver.flights_clean", "check": "year == 2023 & month in [1, 5]", "rows_checked": len(flights_clean), "status": "PASSED"},
        {"table": "silver.flights_clean", "check": "origin in {'EWR', 'JFK', 'LGA'}", "rows_checked": len(flights_clean), "status": "PASSED"},
        {"table": "silver.flights_clean", "check": "arr_delay & dep_delay in [-120, 1440] min", "rows_checked": len(flights_clean), "status": "PASSED"},
        {"table": "silver.flights_clean", "check": "distance > 0 & air_time > 0", "rows_checked": len(flights_clean), "status": "PASSED"},
        {"table": "silver.flights_clean", "check": "hour in [0, 23] & minute in [0, 59]", "rows_checked": len(flights_clean), "status": "PASSED"},
        {"table": "silver.weather_clean", "check": "temp in [-40, 130] F & humid in [0, 100] %", "rows_checked": len(weather_clean), "status": "PASSED"},
        {"table": "silver.weather_clean", "check": "wind_speed in [0, 100] mph & precip >= 0", "rows_checked": len(weather_clean), "status": "PASSED"},
        {"table": "silver.weather_clean", "check": "pressure in [900, 1080] mb & visib in [0, 20] mi", "rows_checked": len(weather_clean), "status": "PASSED"},
    ]

    report = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "schema_framework": f"pandera=={_pa_pkg.__version__}",
        "weather_imputation_strategy": "causal_ffill_6h_then_past_expanding_train_only_fallback",
        "train_end_month": train_end_month,
        "weather_t0_default_fills": t0_default_fills,
        "raw_flights_rows": total_raw_flights,
        "clean_flights_rows": len(flights_clean),
        "dropped_cancelled_rows": dropped_cancelled,
        "dropped_outlier_rows": dropped_outliers,
        "dropped_duplicate_rows": dropped_duplicates,
        "retention_rate_pct": round(100.0 * len(flights_clean) / total_raw_flights, 2),
        "null_counts_before": nulls_before,
        "null_counts_after": nulls_after,
        "raw_weather_rows": len(raw_weather),
        "clean_weather_rows": len(weather_clean),
        "weather_nulls_imputed": weather_nulls_before,
        "missing_airports_enriched": sorted(missing_airports),
        "pandera_checks": pandera_checks,
        "all_checks_passed": True,
    }

    cleaned = {
        "flights_clean": flights_clean,
        "weather_clean": weather_clean,
        "airlines_clean": airlines_clean,
        "airports_clean": airports_clean,
        "planes_clean": planes_clean,
    }
    return cleaned, report


def extract_bronze_tables() -> dict[str, pd.DataFrame]:
    """Read all 5 Bronze tables from PostgreSQL."""
    return {
        "raw_flights": query_dataframe("SELECT * FROM bronze.raw_flights;"),
        "raw_weather": query_dataframe("SELECT * FROM bronze.raw_weather;"),
        "raw_airlines": query_dataframe("SELECT * FROM bronze.raw_airlines;"),
        "raw_airports": query_dataframe("SELECT * FROM bronze.raw_airports;"),
        "raw_planes": query_dataframe("SELECT * FROM bronze.raw_planes;"),
    }


def load_silver_tables(
    cleaned: dict[str, pd.DataFrame],
    target_schema: str = "silver",
) -> dict[str, int]:
    """Ensure all 5 Silver tables exist in target_schema and bulk-load them identically."""
    run_sql_file(SQL_DIR / "03_create_silver_tables.sql")
    if target_schema != "silver":
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {target_schema};")
                for tbl in SILVER_TABLE_NAMES:
                    cur.execute(
                        f"CREATE TABLE IF NOT EXISTS {target_schema}.{tbl} (LIKE silver.{tbl} INCLUDING ALL);"
                    )
            conn.commit()

    counts: dict[str, int] = {}
    for tbl in SILVER_TABLE_NAMES:
        full_tbl = f"{target_schema}.{tbl}"
        counts[full_tbl] = truncate_and_copy(cleaned[tbl], full_tbl)
    return counts


def run_bronze_to_silver_core(
    target_schema: str = "silver",
    report_path: Path | None = None,
    train_end_month: int = TRAIN_END_MONTH,
    bench_tool: str | None = None,
) -> dict[str, Any]:
    """Identical end-to-end Bronze -> Silver ETL + Pandera DQ workload shared across all orchestrators."""
    t0 = time.perf_counter()
    raw = extract_bronze_tables()
    cleaned, dq_report = clean_and_validate_datasets(
        raw_flights=raw["raw_flights"],
        raw_weather=raw["raw_weather"],
        raw_airlines=raw["raw_airlines"],
        raw_airports=raw["raw_airports"],
        raw_planes=raw["raw_planes"],
        train_end_month=train_end_month,
    )
    counts = load_silver_tables(cleaned, target_schema=target_schema)
    elapsed = round(time.perf_counter() - t0, 3)

    dq_report["target_schema"] = target_schema
    dq_report["silver_row_counts"] = counts
    dq_report["total_silver_rows_written"] = int(sum(counts.values()))
    dq_report["elapsed_sec"] = elapsed

    out_report = report_path if report_path is not None else (ARTIFACTS_DIR / "data_quality_report.json")
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(dq_report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "stage": "validate_and_clean_silver",
        "target_schema": target_schema,
        "raw_flights_rows": dq_report["raw_flights_rows"],
        "clean_flights_rows": dq_report["clean_flights_rows"],
        "total_silver_rows_written": dq_report["total_silver_rows_written"],
        "tables_written": len(counts),
        "retention_rate_pct": dq_report["retention_rate_pct"],
        "all_checks_passed": dq_report["all_checks_passed"],
        "elapsed_sec": elapsed,
    }
    if bench_tool:
        peak_rss_mib = 0.0
        try:
            import resource  # POSIX/Linux inside Docker

            peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        except Exception:
            pass
        print(
            f"BENCH_TASK_RESULT|{bench_tool}|{summary['total_silver_rows_written']}|"
            f"{summary['tables_written']}|{elapsed}|{peak_rss_mib}",
            flush=True,
        )
    return summary
