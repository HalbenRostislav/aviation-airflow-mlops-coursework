from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, PREDICTION_HORIZON_HOURS, TRAIN_END_MONTH, VAL_MONTH
from src.db_utils import query_dataframe

# Uninformative Beta(1, 1) / Laplace prior used ONLY on train Day 1 when zero prior days exist.
LAPLACE_UNINFORMATIVE_PRIOR = 0.5


def _compute_sched_elapsed(df: pd.DataFrame) -> pd.Series:
    dep_min = (df["sched_dep_time"] // 100) * 60 + (df["sched_dep_time"] % 100) - df["origin_tz"] * 60
    arr_min = (df["sched_arr_time"] // 100) * 60 + (df["sched_arr_time"] % 100) - df["dest_tz"] * 60
    diff = (arr_min - dep_min) % 1440
    fallback = df["distance_miles"] / 7.5 + 30.0
    diff = np.where(diff < 20, fallback, diff)
    return pd.Series(diff, index=df.index).clip(lower=20.0, upper=900.0)


def _causal_expanding_target_encode(
    df: pd.DataFrame,
    train_mask: pd.Series,
    group_cols: list[str],
    target_col: str,
    smoothing: float = 30.0,
) -> pd.Series:
    """Strictly causal expanding-window Bayesian target encoding.

    - For train rows on date d: uses ONLY train rows with date_sk < d (both for group statistics
      and for the global prior). On the very first day (zero prior days), falls back to the
      uninformative Laplace prior 0.5 so zero future information leaks backward.
    - For val and test rows: uses statistics fitted strictly on the entire train split.
    """
    result = pd.Series(index=df.index, dtype=float)
    train_sub = df.loc[train_mask, ["date_sk"] + group_cols + [target_col]].copy()

    # 1. Strictly past daily global prior inside train
    daily_global = (
        train_sub.groupby("date_sk", as_index=False)[target_col]
        .agg(g_cnt="count", g_sum="sum")
        .sort_values("date_sk")
        .reset_index(drop=True)
    )
    daily_global["past_g_cnt"] = daily_global["g_cnt"].cumsum() - daily_global["g_cnt"]
    daily_global["past_g_sum"] = daily_global["g_sum"].cumsum() - daily_global["g_sum"]
    daily_global["past_prior"] = np.where(
        daily_global["past_g_cnt"] > 0,
        daily_global["past_g_sum"] / daily_global["past_g_cnt"].clip(lower=1),
        LAPLACE_UNINFORMATIVE_PRIOR,
    )

    # 2. Strictly past daily group statistics inside train
    daily_grp = (
        train_sub.groupby(group_cols + ["date_sk"], as_index=False)[target_col]
        .agg(day_cnt="count", day_sum="sum")
        .sort_values(group_cols + ["date_sk"])
        .reset_index(drop=True)
    )
    daily_grp["past_cnt"] = daily_grp.groupby(group_cols)["day_cnt"].cumsum() - daily_grp["day_cnt"]
    daily_grp["past_sum"] = daily_grp.groupby(group_cols)["day_sum"].cumsum() - daily_grp["day_sum"]
    daily_grp = daily_grp.merge(daily_global[["date_sk", "past_prior"]], on="date_sk", how="left")
    daily_grp["encoded"] = (
        daily_grp["past_sum"] + smoothing * daily_grp["past_prior"]
    ) / (daily_grp["past_cnt"] + smoothing)

    train_merged = df.loc[train_mask, group_cols + ["date_sk"]].merge(
        daily_grp[group_cols + ["date_sk", "encoded"]],
        on=group_cols + ["date_sk"],
        how="left",
    )
    result.loc[train_mask] = train_merged["encoded"].to_numpy(dtype=float)

    # 3. Full train-only mapping applied strictly to val and test
    train_prior = float(train_sub[target_col].mean())
    full_train_grp = (
        train_sub.groupby(group_cols, as_index=False)[target_col]
        .agg(cnt="count", s="sum")
    )
    full_train_grp["encoded"] = (
        full_train_grp["s"] + smoothing * train_prior
    ) / (full_train_grp["cnt"] + smoothing)

    post_mask = ~train_mask
    if post_mask.any():
        post_merged = df.loc[post_mask, group_cols].merge(
            full_train_grp[group_cols + ["encoded"]],
            on=group_cols,
            how="left",
        )
        result.loc[post_mask] = post_merged["encoded"].fillna(train_prior).to_numpy(dtype=float)

    return result


def _causal_expanding_origin_baseline(
    df: pd.DataFrame,
    train_mask: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Strictly causal expanding-window origin baseline for early-morning rows without recent departures.

    - Train rows on date d: computed strictly from train rows with date_sk < d (0.0 on Day 1).
    - Val and test rows: computed strictly from the full train split.
    """
    base_rate = pd.Series(index=df.index, dtype=float)
    base_avg = pd.Series(index=df.index, dtype=float)

    train_sub = df.loc[train_mask, ["origin_iata", "date_sk", "is_dep_delayed_15m", "dep_delay_min"]].copy()
    daily = (
        train_sub.groupby(["origin_iata", "date_sk"], as_index=False)
        .agg(
            day_cnt=("is_dep_delayed_15m", "count"),
            day_del=("is_dep_delayed_15m", "sum"),
            day_sum=("dep_delay_min", "sum"),
        )
        .sort_values(["origin_iata", "date_sk"])
        .reset_index(drop=True)
    )
    daily["past_cnt"] = daily.groupby("origin_iata")["day_cnt"].cumsum() - daily["day_cnt"]
    daily["past_del"] = daily.groupby("origin_iata")["day_del"].cumsum() - daily["day_del"]
    daily["past_sum"] = daily.groupby("origin_iata")["day_sum"].cumsum() - daily["day_sum"]
    daily["base_rate"] = np.where(daily["past_cnt"] > 0, daily["past_del"] / daily["past_cnt"].clip(lower=1), 0.0)
    daily["base_avg"] = np.where(daily["past_cnt"] > 0, daily["past_sum"] / daily["past_cnt"].clip(lower=1), 0.0)

    tr_m = df.loc[train_mask, ["origin_iata", "date_sk"]].merge(
        daily[["origin_iata", "date_sk", "base_rate", "base_avg"]],
        on=["origin_iata", "date_sk"],
        how="left",
    )
    base_rate.loc[train_mask] = tr_m["base_rate"].fillna(0.0).to_numpy(dtype=float)
    base_avg.loc[train_mask] = tr_m["base_avg"].fillna(0.0).to_numpy(dtype=float)

    post_mask = ~train_mask
    if post_mask.any():
        full_orig = (
            train_sub.groupby("origin_iata", as_index=False)
            .agg(
                base_rate=("is_dep_delayed_15m", "mean"),
                base_avg=("dep_delay_min", "mean"),
            )
        )
        po_m = df.loc[post_mask, ["origin_iata"]].merge(full_orig, on="origin_iata", how="left")
        base_rate.loc[post_mask] = po_m["base_rate"].fillna(0.0).to_numpy(dtype=float)
        base_avg.loc[post_mask] = po_m["base_avg"].fillna(0.0).to_numpy(dtype=float)

    return base_rate, base_avg


def _compute_observable_departure_lags(
    df: pd.DataFrame,
    horizon_hours: int = PREDICTION_HORIZON_HOURS,
    window_hours: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute airport queue lags strictly from flights that ACTUALLY departed in [T - (horizon+window), T - horizon).

    Every aggregated prior flight has actual_dep_ts < sched_dep_ts - horizon_hours, guaranteeing
    100% real-time observability at prediction cutoff T - horizon_hours with zero look-ahead.
    """
    n = len(df)
    lag_rate = np.full(n, np.nan, dtype=float)
    lag_avg = np.full(n, np.nan, dtype=float)

    epoch = pd.Timestamp("2023-01-01 00:00:00")
    sched_min = ((df["sched_dep_ts"] - epoch).dt.total_seconds() / 60.0).to_numpy(dtype=float)
    actual_dep_min = sched_min + df["dep_delay_min"].to_numpy(dtype=float)
    is_dep_del = df["is_dep_delayed_15m"].to_numpy(dtype=float)
    dep_delay = df["dep_delay_min"].to_numpy(dtype=float)

    horizon_min = float(horizon_hours * 60)
    window_min = float(window_hours * 60)

    for origin in df["origin_iata"].unique():
        mask = (df["origin_iata"] == origin).to_numpy()
        idx = np.flatnonzero(mask)

        ord_actual = np.argsort(actual_dep_min[idx], kind="mergesort")
        sorted_act = actual_dep_min[idx][ord_actual]
        sorted_flag = is_dep_del[idx][ord_actual]
        sorted_del = dep_delay[idx][ord_actual]

        ps_flag = np.concatenate(([0.0], np.cumsum(sorted_flag)))
        ps_del = np.concatenate(([0.0], np.cumsum(sorted_del)))

        cutoff = sched_min[idx] - horizon_min
        win_start = cutoff - window_min

        # Strictly < cutoff guarantees no future or simultaneous departures are ever included
        hi = np.searchsorted(sorted_act, cutoff, side="left")
        lo = np.searchsorted(sorted_act, win_start, side="left")
        cnt = hi - lo

        valid = cnt > 0
        if np.any(valid):
            v_idx = idx[valid]
            v_cnt = cnt[valid].astype(float)
            lag_rate[v_idx] = (ps_flag[hi[valid]] - ps_flag[lo[valid]]) / v_cnt
            lag_avg[v_idx] = (ps_del[hi[valid]] - ps_del[lo[valid]]) / v_cnt

    return lag_rate, lag_avg


def _attach_lagged_weather(
    df: pd.DataFrame,
    weather_df: pd.DataFrame,
    horizon_hours: int = PREDICTION_HORIZON_HOURS,
    train_end_month: int = TRAIN_END_MONTH,
) -> pd.DataFrame:
    """Attach strictly pre-departure NOAA ASOS weather observed at floor_hour(T - horizon_hours).

    Fallback chain (100% causal):
      1. Exact station observation at floor_hour(T - horizon_hours).
      2. Station observation 1 hour earlier (T - horizon_hours - 1h).
      3. Train-only (origin, hour) -> origin -> global train median from silver.weather_clean.
    """
    w = weather_df.copy()
    w["obs_ts"] = pd.to_datetime(w[["year", "month", "day", "hour"]])
    w = w.drop_duplicates(subset=["origin", "obs_ts"]).reset_index(drop=True)

    w_cols = {
        "temp": "temp_f_lag2h",
        "dewp": "dewp_f_lag2h",
        "humid": "humid_pct_lag2h",
        "wind_speed": "wind_speed_mph_lag2h",
        "precip": "precip_in_lag2h",
        "visib": "visib_miles_lag2h",
        "pressure": "pressure_mb_lag2h",
    }

    target_ts = (df["sched_dep_ts"] - pd.Timedelta(hours=horizon_hours)).dt.floor("h")
    fallback_ts = target_ts - pd.Timedelta(hours=1)

    lookup = w[["origin", "obs_ts"] + list(w_cols.keys())].rename(columns={"origin": "origin_iata"})
    primary = pd.DataFrame({"origin_iata": df["origin_iata"].to_numpy(), "obs_ts": target_ts.to_numpy()}).merge(
        lookup, on=["origin_iata", "obs_ts"], how="left"
    )
    secondary = pd.DataFrame({"origin_iata": df["origin_iata"].to_numpy(), "obs_ts": fallback_ts.to_numpy()}).merge(
        lookup, on=["origin_iata", "obs_ts"], how="left"
    )

    train_w = w[w["month"] <= train_end_month]
    obs_hour = target_ts.dt.hour
    out = df.copy()

    for raw_c, feat_c in w_cols.items():
        vals = primary[raw_c].fillna(secondary[raw_c])
        if vals.isna().any():
            if raw_c == "precip":
                vals = vals.fillna(0.0)
            else:
                oh_med = train_w.groupby(["origin", "hour"])[raw_c].median()
                orig_med = train_w.groupby("origin")[raw_c].median()
                glob_med = float(train_w[raw_c].median())
                keys = pd.MultiIndex.from_arrays([df["origin_iata"].to_numpy(), obs_hour.to_numpy()])
                fill_oh = pd.Series(oh_med.reindex(keys).to_numpy(), index=vals.index)
                fill_orig = pd.Series(df["origin_iata"].map(orig_med).to_numpy(), index=vals.index)
                vals = vals.fillna(fill_oh).fillna(fill_orig).fillna(glob_med)
        out[feat_c] = vals.to_numpy(dtype=float)

    out["bad_weather_flag_lag2h"] = (
        (out["precip_in_lag2h"] > 0.05)
        | (out["visib_miles_lag2h"] < 5.0)
        | (out["wind_speed_mph_lag2h"] > 20.0)
    ).astype(int)
    return out


def feature_engineering() -> dict[str, Any]:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    sql = """
    SELECT
        f.flight_sk,
        f.flight_key,
        f.date_sk,
        d.flight_date,
        d.year,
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

    weather_df = query_dataframe(
        "SELECT origin, year, month, day, hour, temp, dewp, humid, wind_speed, precip, visib, pressure "
        "FROM silver.weather_clean;"
    )

    # Full timetable scheduled congestion from bronze.raw_flights (includes later-cancelled flights
    # so congestion reflects the genuine pre-departure schedule with zero post-hoc outcome leakage).
    sched_origin_df = query_dataframe(
        """
        SELECT
            origin AS origin_iata,
            (year * 10000 + month * 100 + day)::INT AS date_sk,
            (FLOOR(sched_dep_time / 100.0)::INT % 24) AS sched_dep_hour,
            COUNT(*)::DOUBLE PRECISION AS origin_hourly_flights
        FROM bronze.raw_flights
        WHERE sched_dep_time IS NOT NULL
        GROUP BY origin, (year * 10000 + month * 100 + day)::INT, (FLOOR(sched_dep_time / 100.0)::INT % 24);
        """
    )
    sched_dest_df = query_dataframe(
        """
        SELECT
            dest AS dest_iata,
            (year * 10000 + month * 100 + day)::INT AS date_sk,
            (FLOOR(sched_arr_time / 100.0)::INT % 24) AS sched_arr_hour,
            COUNT(*)::DOUBLE PRECISION AS dest_hourly_arrivals
        FROM bronze.raw_flights
        WHERE sched_arr_time IS NOT NULL
        GROUP BY dest, (year * 10000 + month * 100 + day)::INT, (FLOOR(sched_arr_time / 100.0)::INT % 24);
        """
    )

    # Exact scheduled departure timestamp for strict T - PREDICTION_HORIZON_HOURS observability
    sched_minutes_of_day = (df["sched_dep_time"] // 100) * 60 + (df["sched_dep_time"] % 100)
    df["sched_dep_ts"] = pd.to_datetime(df["flight_date"]) + pd.to_timedelta(sched_minutes_of_day, unit="m")

    # Chronological split: Jan-Mar train, Apr val, May test
    df["split"] = np.where(
        df["month"] <= TRAIN_END_MONTH,
        "train",
        np.where(df["month"] == VAL_MONTH, "val", "test"),
    )
    train_mask = df["split"] == "train"

    # Cyclic & temporal schedule features (known weeks before departure)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["sched_dep_hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["sched_dep_hour"] / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["is_peak_hour"] = df["sched_dep_hour"].between(16, 21).astype(int)

    # Scheduled duration & aircraft features (train-only medians for static fleet attributes)
    df["sched_elapsed_min"] = _compute_sched_elapsed(df)
    med_plane_year = float(df.loc[train_mask, "plane_year"].median())
    med_plane_seats = float(df.loc[train_mask, "plane_seats"].median())
    med_plane_engines = float(df.loc[train_mask, "plane_engines"].median())

    df["aircraft_age"] = (2023.0 - df["plane_year"].fillna(med_plane_year)).clip(lower=0.0, upper=60.0)
    df["plane_seats"] = df["plane_seats"].fillna(med_plane_seats).astype(float)
    df["plane_engines"] = df["plane_engines"].fillna(med_plane_engines).astype(float)

    # Strictly pre-departure NOAA ASOS weather lagged by PREDICTION_HORIZON_HOURS (T - 2h)
    df = _attach_lagged_weather(df, weather_df, horizon_hours=PREDICTION_HORIZON_HOURS, train_end_month=TRAIN_END_MONTH)

    # Scheduled timetable congestion (from bronze.raw_flights)
    df["sched_arr_hour"] = (df["sched_arr_time"] // 100) % 24
    df = df.merge(sched_origin_df, on=["origin_iata", "date_sk", "sched_dep_hour"], how="left")
    df = df.merge(sched_dest_df, on=["dest_iata", "date_sk", "sched_arr_hour"], how="left")
    df["origin_hourly_flights"] = df["origin_hourly_flights"].fillna(1.0).astype(float)
    df["dest_hourly_arrivals"] = df["dest_hourly_arrivals"].fillna(1.0).astype(float)

    # Strictly observable airport departure queue lags: actual departures in [T - 4h, T - 2h)
    df["is_dep_delayed_15m"] = (df["dep_delay_min"] > 15.0).astype(float)
    lag_rate, lag_avg = _compute_observable_departure_lags(df, horizon_hours=PREDICTION_HORIZON_HOURS, window_hours=2)
    base_rate, base_avg = _causal_expanding_origin_baseline(df, train_mask)
    df["origin_prev_dep_delay_rate"] = pd.Series(lag_rate, index=df.index).fillna(base_rate).astype(float)
    df["origin_prev_avg_dep_delay"] = pd.Series(lag_avg, index=df.index).fillna(base_avg).astype(float)

    # Strictly causal expanding-window Bayesian target encoding (zero self or future leakage)
    df["carrier_hist_delay_rate"] = _causal_expanding_target_encode(df, train_mask, ["carrier_code"], "is_delayed_15m", 50.0)
    df["route_hist_delay_rate"] = _causal_expanding_target_encode(df, train_mask, ["route_code"], "is_delayed_15m", 30.0)
    df["dest_hist_delay_rate"] = _causal_expanding_target_encode(df, train_mask, ["dest_iata"], "is_delayed_15m", 30.0)
    df["origin_hour_hist_delay_rate"] = _causal_expanding_target_encode(
        df, train_mask, ["origin_iata", "sched_dep_hour"], "is_delayed_15m", 30.0
    )

    numeric_features = [
        "month", "day_of_week", "is_weekend", "sched_dep_hour", "hour_sin", "hour_cos",
        "dow_sin", "dow_cos", "is_peak_hour", "distance_miles", "sched_elapsed_min",
        "aircraft_age", "plane_seats", "plane_engines",
        "temp_f_lag2h", "dewp_f_lag2h", "humid_pct_lag2h", "wind_speed_mph_lag2h",
        "precip_in_lag2h", "visib_miles_lag2h", "pressure_mb_lag2h", "bad_weather_flag_lag2h",
        "origin_hourly_flights", "dest_hourly_arrivals",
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
    assert not feat_df[numeric_features].isna().any().any(), "Unexpected NaN in engineered numeric features"

    feat_path = ARTIFACTS_DIR / "features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    split_counts = feat_df["split"].value_counts().to_dict()
    split_rates = feat_df.groupby("split")["is_delayed_15m"].mean().round(4).to_dict()

    schema_meta = {
        "total_rows": len(feat_df),
        "prediction_horizon_hours": PREDICTION_HORIZON_HOURS,
        "weather_lag_hours": PREDICTION_HORIZON_HOURS,
        "queue_lag_window_hours": [PREDICTION_HORIZON_HOURS + 2, PREDICTION_HORIZON_HOURS],
        "queue_lag_definition": "actual_departures_completed_strictly_before_T_minus_2h",
        "scheduled_congestion_source": "bronze.raw_flights (full timetable including later-cancelled flights)",
        "target_encoding_strategy": "causal_daily_expanding_window_train_and_train_only_val_test",
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target_col": "is_delayed_15m",
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "split_delay_rates": {k: float(v) for k, v in split_rates.items()},
        "leakage_excluded_columns": ["dep_delay_min", "dep_time", "arr_time", "air_time_min", "t0_departure_hour_weather"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (ARTIFACTS_DIR / "feature_schema.json").write_text(json.dumps(schema_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "stage": "feature_engineering",
        "total_rows": len(feat_df),
        "num_features": len(numeric_features) + len(categorical_features),
        "prediction_horizon_hours": PREDICTION_HORIZON_HOURS,
        "split_counts": schema_meta["split_counts"],
        "elapsed_sec": schema_meta["elapsed_sec"],
    }


if __name__ == "__main__":
    print(feature_engineering())
