from __future__ import annotations

import numpy as np
import pandas as pd
try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa
import pytest

from src.features import (
    LAPLACE_UNINFORMATIVE_PRIOR,
    _causal_expanding_target_encode,
    _compute_observable_departure_lags,
)
from src.silver_core import FLIGHTS_SCHEMA, _causal_impute_weather


def test_expanding_target_encoding_blocks_future_leakage() -> None:
    """Changing future train days (or val/test targets) must NEVER alter earlier train encodings."""
    df_a = pd.DataFrame(
        {
            "date_sk": [20230101, 20230102, 20230103, 20230401],
            "carrier_code": ["B6", "B6", "B6", "B6"],
            "is_delayed_15m": [0, 0, 1, 1],
        }
    )
    train_mask = df_a["date_sk"] < 20230401

    df_b = df_a.copy()
    df_b.loc[2, "is_delayed_15m"] = 0  # Flip future train day (Jan 3)
    df_b.loc[3, "is_delayed_15m"] = 0  # Flip April validation label

    enc_a = _causal_expanding_target_encode(df_a, train_mask, ["carrier_code"], "is_delayed_15m", smoothing=30.0)
    enc_b = _causal_expanding_target_encode(df_b, train_mask, ["carrier_code"], "is_delayed_15m", smoothing=30.0)

    # Day 1 has zero prior days -> uninformative Laplace prior 0.5
    assert enc_a.iloc[0] == pytest.approx(LAPLACE_UNINFORMATIVE_PRIOR)
    # Day 2 encoding must be bit-for-bit identical even when Day 3 target changes
    assert enc_a.iloc[1] == pytest.approx(enc_b.iloc[1])
    # Day 4 (val) depends on full Jan 1-3 train history, never on its own val target
    df_c = df_a.copy()
    df_c.loc[3, "is_delayed_15m"] = 0
    enc_c = _causal_expanding_target_encode(df_c, train_mask, ["carrier_code"], "is_delayed_15m", smoothing=30.0)
    assert enc_a.iloc[3] == pytest.approx(enc_c.iloc[3])


def test_queue_lags_respect_t_minus_2h_cutoff() -> None:
    """For a 14:00 flight (cutoff 12:00), a 11:45 flight that actually took off at 12:25 must be excluded."""
    df = pd.DataFrame(
        {
            "origin_iata": ["JFK", "JFK", "JFK"],
            "sched_dep_ts": pd.to_datetime(
                ["2023-02-10 11:00:00", "2023-02-10 11:45:00", "2023-02-10 14:00:00"]
            ),
            # Flight 0: actual dep 11:30 (< 12:00, observable!)
            # Flight 1: actual dep 12:25 (>= 12:00, NOT observable at 12:00!)
            # Flight 2: target flight scheduled at 14:00
            "dep_delay_min": [30.0, 40.0, 5.0],
            "is_dep_delayed_15m": [1, 1, 0],
        }
    )
    lag_rate, lag_avg = _compute_observable_departure_lags(df, horizon_hours=2, window_hours=2)

    assert lag_rate[2] == pytest.approx(1.0)
    assert lag_avg[2] == pytest.approx(30.0)  # Strictly Flight 0 (30 min), excluding Flight 1 (40 min)


def test_causal_weather_imputation_no_april_may_leakage() -> None:
    """Long (>6h) gaps in winter train months must never pull medians from April-May."""
    rows = []
    # Jan 1 hours 0..10: hour 0 has temp=30.0, hours 1..8 are NaN (hour 8 exceeds 6h ffill limit)
    for h in range(10):
        rows.append(
            {
                "origin": "EWR",
                "year": 2023,
                "month": 1,
                "day": 1,
                "hour": h,
                "temp": 30.0 if h == 0 else np.nan,
                "dewp": 20.0,
                "humid": 65.0,
                "wind_speed": 10.0,
                "precip": 0.0,
                "pressure": 1015.0,
                "visib": 10.0,
            }
        )
    # May rows with extreme summer heat
    for h in range(10):
        rows.append(
            {
                "origin": "EWR",
                "year": 2023,
                "month": 5,
                "day": 1,
                "hour": h,
                "temp": 95.0,
                "dewp": 60.0,
                "humid": 50.0,
                "wind_speed": 8.0,
                "precip": 0.0,
                "pressure": 1012.0,
                "visib": 10.0,
            }
        )
    w1 = pd.DataFrame(rows)
    w2 = w1.copy()
    w2.loc[w2["month"] == 5, "temp"] = 125.0

    imp1, _ = _causal_impute_weather(w1, train_end_month=3)
    imp2, _ = _causal_impute_weather(w2, train_end_month=3)
    jan_mask = imp1["month"] == 1
    assert np.allclose(imp1.loc[jan_mask, "temp"], imp2.loc[jan_mask, "temp"])
    assert imp1.loc[(imp1["month"] == 1) & (imp1["hour"] == 8), "temp"].iloc[0] == pytest.approx(30.0)


def test_pandera_schema_rejects_corrupted_silver_rows() -> None:
    """Pandera FLIGHTS_SCHEMA must fail with SchemaErrors on duplicate flight_key or out-of-range arr_delay."""
    bad_df = pd.DataFrame(
        [
            {
                "flight_key": "2023-01-15_B6101_JFK-LAX_1400",
                "year": 2023,
                "month": 1,
                "day": 15,
                "dep_time": 1405,
                "sched_dep_time": 1400,
                "dep_delay": 5.0,
                "arr_time": 1730,
                "sched_arr_time": 1720,
                "arr_delay": 2500.0,  # Invalid: > 1440 min
                "carrier": "B6",
                "flight": 101,
                "tailnum": "N923JB",
                "origin": "JFK",
                "dest": "LAX",
                "air_time": 310.0,
                "distance": 2475.0,
                "hour": 14,
                "minute": 0,
            },
            {
                "flight_key": "2023-01-15_B6101_JFK-LAX_1400",  # Invalid: duplicate flight_key
                "year": 2023,
                "month": 1,
                "day": 15,
                "dep_time": 1405,
                "sched_dep_time": 1400,
                "dep_delay": 5.0,
                "arr_time": 1730,
                "sched_arr_time": 1720,
                "arr_delay": 10.0,
                "carrier": "B6",
                "flight": 101,
                "tailnum": "N923JB",
                "origin": "JFK",
                "dest": "LAX",
                "air_time": 310.0,
                "distance": 2475.0,
                "hour": 14,
                "minute": 0,
            },
        ]
    )
    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        FLIGHTS_SCHEMA.validate(bad_df, lazy=True)
    assert len(exc_info.value.failure_cases) >= 2
