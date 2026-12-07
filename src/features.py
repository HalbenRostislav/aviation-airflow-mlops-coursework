from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.db_utils import query_dataframe


def _compute_sched_elapsed(df: pd.DataFrame) -> pd.Series:
    dep_min = (df["sched_dep_time"] // 100) * 60 + (df["sched_dep_time"] % 100) - df["origin_tz"] * 60
    arr_min = (df["sched_arr_time"] // 100) * 60 + (df["sched_arr_time"] % 100) - df["dest_tz"] * 60
    diff = (arr_min - dep_min) % 1440
    fallback = df["distance_miles"] / 7.5 + 30.0
    diff = np.where(diff < 20, fallback, diff)
    return pd.Series(diff, index=df.index).clip(lower=20.0, upper=900.0)


def _smoothed_target_encode(
    train_df: pd.DataFrame,
    full_df: pd.DataFrame,
    group_cols: list[str],
    target_col: str,
    prior: float,
    smoothing: float = 30.0,
) -> pd.Series:
    agg = train_df.groupby(group_cols)[target_col].agg(["count", "mean"]).reset_index()
    agg["encoded"] = (agg["count"] * agg["mean"] + smoothing * prior) / (agg["count"] + smoothing)
    merged = full_df[group_cols].merge(agg[group_cols + ["encoded"]], on=group_cols, how="left")
    return merged["encoded"].fillna(prior).astype(float)


def feature_engineering() -> dict[str, Any]:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    sql = """
    SELECT
        f.flight_sk,
        f.flight_key,
        f.date_sk,
        d.month,
        d.day,
        d.day_of_week,
        CASE WHEN d.is_weekend THEN 1 ELSE 0 END AS is_weekend,
        da.carrier_code,
        orig.iata_code AS origin_iata,
        COALESCE(orig.tz_offset, -5.0) AS origin_tz,
        dest.iata_code AS dest_iata,
        COALESCE(dest.tz_offset, -5.0) AS dest_tz,
        f.route_code,
        f.sched_dep_time,
        f.sched_dep_hour,
        f.sched_arr_time,
        f.distance_miles,
        f.temp_f,
        f.dewp_f,
        f.humid_pct,
        f.wind_speed_mph,
        f.precip_in,
        f.visib_miles,
        f.pressure_mb,
        f.dep_delay_min,
        f.is_delayed_15m,
        p.year AS plane_year,
        p.seats AS plane_seats,
        p.engines AS plane_engines
    FROM gold.fact_flights f
    JOIN gold.dim_date d ON d.date_sk = f.date_sk
    JOIN gold.dim_airline da ON da.airline_sk = f.airline_sk
    JOIN gold.dim_airport orig ON orig.airport_sk = f.origin_airport_sk
    JOIN gold.dim_airport dest ON dest.airport_sk = f.dest_airport_sk
    LEFT JOIN silver.planes_clean p ON p.tailnum = f.tailnum
    ORDER BY f.date_sk, f.sched_dep_time, f.flight_sk;
    """
    df = query_dataframe(sql)

    # Chronological split: Jan-Mar train, Apr val, May test
    df["split"] = np.where(df["month"] <= 3, "train", np.where(df["month"] == 4, "val", "test"))

    # Cyclic & temporal pre-departure features
    df["hour_sin"] = np.sin(2.0 * np.pi * df["sched_dep_hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["sched_dep_hour"] / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["is_peak_hour"] = df["sched_dep_hour"].between(16, 21).astype(int)

    # Scheduled duration & aircraft features
    df["sched_elapsed_min"] = _compute_sched_elapsed(df)
    train_mask = df["split"] == "train"
    med_plane_year = float(df.loc[train_mask, "plane_year"].median())
    med_plane_seats = float(df.loc[train_mask, "plane_seats"].median())
    med_plane_engines = float(df.loc[train_mask, "plane_engines"].median())

    df["aircraft_age"] = (2023.0 - df["plane_year"].fillna(med_plane_year)).clip(lower=0.0, upper=60.0)
    df["plane_seats"] = df["plane_seats"].fillna(med_plane_seats).astype(float)
    df["plane_engines"] = df["plane_engines"].fillna(med_plane_engines).astype(float)

    # Weather severity composite flag
    df["bad_weather_flag"] = (
        (df["precip_in"] > 0.05) | (df["visib_miles"] < 5.0) | (df["wind_speed_mph"] > 20.0)
    ).astype(int)

    # Scheduled congestion features (100% known pre-departure)
    df["origin_hourly_flights"] = df.groupby(["origin_iata", "date_sk", "sched_dep_hour"])["flight_sk"].transform("count").astype(float)
    df["sched_arr_hour"] = (df["sched_arr_time"] // 100) % 24
    df["dest_hourly_arrivals"] = df.groupby(["dest_iata", "date_sk", "sched_arr_hour"])["flight_sk"].transform("count").astype(float)

    # Strictly lagged origin departure congestion (2-3 hours prior at the same origin airport)
    df["is_dep_delayed_15m"] = (df["dep_delay_min"] > 15.0).astype(float)
    hourly_dep = (
        df.groupby(["origin_iata", "date_sk", "sched_dep_hour"], as_index=False)
        .agg(
            n_flights=("flight_sk", "count"),
            n_dep_del=("is_dep_delayed_15m", "sum"),
            sum_dep_del=("dep_delay_min", "sum"),
        )
    )

    lag2 = hourly_dep.copy()
    lag2["sched_dep_hour"] = lag2["sched_dep_hour"] + 2
    lag3 = hourly_dep.copy()
    lag3["sched_dep_hour"] = lag3["sched_dep_hour"] + 3

    lag_combined = pd.concat([lag2, lag3], ignore_index=True)
    lag_agg = lag_combined.groupby(["origin_iata", "date_sk", "sched_dep_hour"], as_index=False).sum()
    lag_agg["origin_prev_dep_delay_rate"] = lag_agg["n_dep_del"] / lag_agg["n_flights"].clip(lower=1)
    lag_agg["origin_prev_avg_dep_delay"] = lag_agg["sum_dep_del"] / lag_agg["n_flights"].clip(lower=1)

    df = df.merge(
        lag_agg[["origin_iata", "date_sk", "sched_dep_hour", "origin_prev_dep_delay_rate", "origin_prev_avg_dep_delay"]],
        on=["origin_iata", "date_sk", "sched_dep_hour"],
        how="left",
    )

    # Fill early-morning rows (without flights 2-3h earlier) using train origin baseline
    origin_base = (
        df.loc[train_mask]
        .groupby("origin_iata", as_index=False)
        .agg(
            base_rate=("is_dep_delayed_15m", "mean"),
            base_avg=("dep_delay_min", "mean"),
        )
    )
    df = df.merge(origin_base, on="origin_iata", how="left")
    df["origin_prev_dep_delay_rate"] = df["origin_prev_dep_delay_rate"].fillna(df["base_rate"]).astype(float)
    df["origin_prev_avg_dep_delay"] = df["origin_prev_avg_dep_delay"].fillna(df["base_avg"]).astype(float)

    # Fit smoothed target encodings ONLY on train split
    train_df = df.loc[train_mask].copy()
    prior = float(train_df["is_delayed_15m"].mean())

    df["carrier_hist_delay_rate"] = _smoothed_target_encode(train_df, df, ["carrier_code"], "is_delayed_15m", prior, 50.0)
    df["route_hist_delay_rate"] = _smoothed_target_encode(train_df, df, ["route_code"], "is_delayed_15m", prior, 30.0)
    df["dest_hist_delay_rate"] = _smoothed_target_encode(train_df, df, ["dest_iata"], "is_delayed_15m", prior, 30.0)
    df["origin_hour_hist_delay_rate"] = _smoothed_target_encode(
        train_df, df, ["origin_iata", "sched_dep_hour"], "is_delayed_15m", prior, 30.0
    )

    numeric_features = [
        "month", "day_of_week", "is_weekend", "sched_dep_hour", "hour_sin", "hour_cos",
        "dow_sin", "dow_cos", "is_peak_hour", "distance_miles", "sched_elapsed_min",
        "aircraft_age", "plane_seats", "plane_engines",
        "temp_f", "dewp_f", "humid_pct", "wind_speed_mph", "precip_in", "visib_miles", "pressure_mb",
        "bad_weather_flag", "origin_hourly_flights", "dest_hourly_arrivals",
        "origin_prev_dep_delay_rate", "origin_prev_avg_dep_delay",
        "carrier_hist_delay_rate", "route_hist_delay_rate", "dest_hist_delay_rate", "origin_hour_hist_delay_rate",
    ]
    categorical_features = ["carrier_code", "origin_iata", "dest_iata"]

    keep_cols = (
        ["flight_sk", "flight_key", "date_sk", "route_code", "split", "is_delayed_15m"]
        + categorical_features
        + numeric_features
    )
    feat_df = df[keep_cols].copy()
    feat_path = ARTIFACTS_DIR / "features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    split_counts = feat_df["split"].value_counts().to_dict()
    split_rates = feat_df.groupby("split")["is_delayed_15m"].mean().round(4).to_dict()

    schema_meta = {
        "total_rows": len(feat_df),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target_col": "is_delayed_15m",
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "split_delay_rates": {k: float(v) for k, v in split_rates.items()},
        "leakage_excluded_columns": ["dep_delay_min", "dep_time", "arr_time", "air_time_min"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (ARTIFACTS_DIR / "feature_schema.json").write_text(json.dumps(schema_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "stage": "feature_engineering",
        "total_rows": len(feat_df),
        "num_features": len(numeric_features) + len(categorical_features),
        "split_counts": schema_meta["split_counts"],
        "elapsed_sec": schema_meta["elapsed_sec"],
    }


if __name__ == "__main__":
    print(feature_engineering())
