from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import pandera as pa
from pandera import Check, Column, DataFrameSchema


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


def clean_and_validate_datasets(
    raw_flights: pd.DataFrame,
    raw_weather: pd.DataFrame,
    raw_airlines: pd.DataFrame,
    raw_airports: pd.DataFrame,
    raw_planes: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Clean raw Bronze tables, validate via Pandera, and build a DQ report."""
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

    # 4. Clean weather with hierarchical median imputation
    w = raw_weather.copy()
    for ic in ["year", "month", "day", "hour"]:
        w[ic] = w[ic].astype(int)
    w = w.drop_duplicates(subset=["origin", "year", "month", "day", "hour"]).reset_index(drop=True)

    weather_nulls_before = {
        c: int(w[c].isna().sum()) for c in ["temp", "dewp", "humid", "wind_speed", "precip", "pressure", "visib"]
    }
    w["precip"] = w["precip"].fillna(0.0).clip(lower=0.0)
    w["wind_speed"] = w["wind_speed"].clip(lower=0.0, upper=100.0)
    for col in ["temp", "dewp", "humid", "wind_speed", "pressure", "visib"]:
        grp_med = w.groupby(["origin", "month", "hour"])[col].transform("median")
        w[col] = w[col].fillna(grp_med).fillna(float(w[col].median()))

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
        "schema_framework": f"pandera=={pa.__version__}",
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
