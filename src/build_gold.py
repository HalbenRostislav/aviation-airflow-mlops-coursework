from __future__ import annotations

import json
import time
from typing import Any

from src.config import ARTIFACTS_DIR, SQL_DIR, TRAIN_END_MONTH
from src.db_utils import get_connection, query_dataframe, run_sql_file


UK_DAYS = {
    0: "Понеділок",
    1: "Вівторок",
    2: "Середа",
    3: "Четвер",
    4: "П'ятниця",
    5: "Субота",
    6: "Неділя",
}


def build_star_schema_gold() -> dict[str, Any]:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    run_sql_file(SQL_DIR / "04_create_gold_star.sql")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                TRUNCATE TABLE
                    gold.ml_flight_predictions,
                    gold.fact_flights,
                    gold.dim_date,
                    gold.dim_airline,
                    gold.dim_airport
                RESTART IDENTITY CASCADE;
                """
            )

            # 1. dim_date
            cur.execute(
                """
                INSERT INTO gold.dim_date (
                    date_sk, flight_date, year, quarter, month, day,
                    day_of_week, day_name, is_weekend, season
                )
                SELECT DISTINCT
                    (year * 10000 + month * 100 + day)::INT AS date_sk,
                    flight_date,
                    year,
                    EXTRACT(QUARTER FROM flight_date)::INT AS quarter,
                    month,
                    day,
                    EXTRACT(ISODOW FROM flight_date)::INT AS day_of_week,
                    CASE EXTRACT(ISODOW FROM flight_date)::INT
                        WHEN 1 THEN 'Понеділок'
                        WHEN 2 THEN 'Вівторок'
                        WHEN 3 THEN 'Середа'
                        WHEN 4 THEN 'Четвер'
                        WHEN 5 THEN 'П''ятниця'
                        WHEN 6 THEN 'Субота'
                        ELSE 'Неділя'
                    END AS day_name,
                    EXTRACT(ISODOW FROM flight_date)::INT IN (6, 7) AS is_weekend,
                    CASE
                        WHEN month IN (12, 1, 2) THEN 'Зима'
                        WHEN month IN (3, 4, 5) THEN 'Весна'
                        WHEN month IN (6, 7, 8) THEN 'Літо'
                        ELSE 'Осінь'
                    END AS season
                FROM silver.flights_clean
                ORDER BY date_sk;
                """
            )

            # 2. dim_airline
            cur.execute(
                """
                INSERT INTO gold.dim_airline (
                    carrier_code, airline_name, total_flights,
                    avg_dep_delay, avg_arr_delay, delay_rate_15m
                )
                SELECT
                    a.carrier,
                    a.name,
                    COUNT(f.flight_key)::INT AS total_flights,
                    ROUND(AVG(f.dep_delay)::NUMERIC, 3)::DOUBLE PRECISION AS avg_dep_delay,
                    ROUND(AVG(f.arr_delay)::NUMERIC, 3)::DOUBLE PRECISION AS avg_arr_delay,
                    ROUND(AVG(CASE WHEN f.arr_delay > 15 THEN 1.0 ELSE 0.0 END)::NUMERIC, 4)::DOUBLE PRECISION AS delay_rate_15m
                FROM silver.airlines_clean a
                JOIN silver.flights_clean f ON f.carrier = a.carrier
                GROUP BY a.carrier, a.name
                ORDER BY total_flights DESC;
                """
            )

            # 3. dim_airport
            cur.execute(
                """
                INSERT INTO gold.dim_airport (
                    iata_code, airport_name, lat, lon, altitude_ft, tz_offset, is_nyc_hub
                )
                SELECT
                    faa,
                    name,
                    lat,
                    lon,
                    alt,
                    tz,
                    faa IN ('EWR', 'JFK', 'LGA') AS is_nyc_hub
                FROM silver.airports_clean
                ORDER BY faa;
                """
            )

            # 4. fact_flights (joined with Silver weather + dimension surrogate keys; train-only fallback medians)
            cur.execute(
                f"""
                WITH weather_defaults AS (
                    SELECT
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY temp) AS med_temp,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY dewp) AS med_dewp,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY humid) AS med_humid,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY wind_speed) AS med_wind,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pressure) AS med_pressure,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY visib) AS med_visib
                    FROM silver.weather_clean
                    WHERE month <= {TRAIN_END_MONTH}
                )
                INSERT INTO gold.fact_flights (
                    flight_key, date_sk, airline_sk, origin_airport_sk, dest_airport_sk,
                    route_code, flight_number, tailnum,
                    sched_dep_time, sched_dep_hour, sched_arr_time,
                    dep_delay_min, arr_delay_min, air_time_min, distance_miles,
                    temp_f, dewp_f, humid_pct, wind_speed_mph, precip_in, visib_miles, pressure_mb,
                    is_delayed_15m
                )
                SELECT
                    f.flight_key,
                    (f.year * 10000 + f.month * 100 + f.day)::INT AS date_sk,
                    da.airline_sk,
                    orig.airport_sk AS origin_airport_sk,
                    dest.airport_sk AS dest_airport_sk,
                    f.origin || '-' || f.dest AS route_code,
                    f.flight AS flight_number,
                    f.tailnum,
                    f.sched_dep_time,
                    FLOOR(f.sched_dep_time / 100.0)::INT % 24 AS sched_dep_hour,
                    f.sched_arr_time,
                    f.dep_delay,
                    f.arr_delay,
                    f.air_time,
                    f.distance,
                    COALESCE(w.temp, wd.med_temp),
                    COALESCE(w.dewp, wd.med_dewp),
                    COALESCE(w.humid, wd.med_humid),
                    COALESCE(w.wind_speed, wd.med_wind),
                    COALESCE(w.precip, 0.0),
                    COALESCE(w.visib, wd.med_visib),
                    COALESCE(w.pressure, wd.med_pressure),
                    CASE WHEN f.arr_delay > 15.0 THEN 1 ELSE 0 END AS is_delayed_15m
                FROM silver.flights_clean f
                JOIN gold.dim_airline da ON da.carrier_code = f.carrier
                JOIN gold.dim_airport orig ON orig.iata_code = f.origin
                JOIN gold.dim_airport dest ON dest.iata_code = f.dest
                LEFT JOIN silver.weather_clean w
                    ON w.origin = f.origin
                   AND w.year = f.year
                   AND w.month = f.month
                   AND w.day = f.day
                   AND w.hour = f.hour
                CROSS JOIN weather_defaults wd;
                """
            )
        conn.commit()

    tables = [
        "bronze.raw_flights", "bronze.raw_weather", "bronze.raw_airlines",
        "bronze.raw_airports", "bronze.raw_planes",
        "silver.flights_clean", "silver.weather_clean", "silver.airlines_clean",
        "silver.airports_clean", "silver.planes_clean",
        "gold.dim_date", "gold.dim_airline", "gold.dim_airport", "gold.fact_flights",
    ]
    table_counts: dict[str, int] = {}
    for tbl in tables:
        cnt_df = query_dataframe(f"SELECT COUNT(*)::BIGINT AS n FROM {tbl};")
        table_counts[tbl] = int(cnt_df["n"].iloc[0])

    hourly_df = query_dataframe(
        """
        SELECT
            sched_dep_hour,
            COUNT(*)::INT AS flights,
            ROUND(AVG(is_delayed_15m)::NUMERIC, 4)::DOUBLE PRECISION AS delay_rate,
            ROUND(AVG(arr_delay_min)::NUMERIC, 2)::DOUBLE PRECISION AS avg_arr_delay
        FROM gold.fact_flights
        GROUP BY sched_dep_hour
        ORDER BY sched_dep_hour;
        """
    )
    airline_df = query_dataframe(
        """
        SELECT carrier_code, airline_name, total_flights, avg_dep_delay, avg_arr_delay, delay_rate_15m
        FROM gold.dim_airline
        ORDER BY total_flights DESC;
        """
    )
    monthly_df = query_dataframe(
        """
        SELECT
            d.month,
            COUNT(*)::INT AS flights,
            ROUND(AVG(f.is_delayed_15m)::NUMERIC, 4)::DOUBLE PRECISION AS delay_rate,
            ROUND(AVG(f.arr_delay_min)::NUMERIC, 2)::DOUBLE PRECISION AS avg_arr_delay
        FROM gold.fact_flights f
        JOIN gold.dim_date d ON d.date_sk = f.date_sk
        GROUP BY d.month
        ORDER BY d.month;
        """
    )
    origin_df = query_dataframe(
        """
        SELECT
            a.iata_code,
            COUNT(*)::INT AS flights,
            ROUND(AVG(f.is_delayed_15m)::NUMERIC, 4)::DOUBLE PRECISION AS delay_rate,
            ROUND(AVG(f.arr_delay_min)::NUMERIC, 2)::DOUBLE PRECISION AS avg_arr_delay
        FROM gold.fact_flights f
        JOIN gold.dim_airport a ON a.airport_sk = f.origin_airport_sk
        GROUP BY a.iata_code
        ORDER BY flights DESC;
        """
    )

    stats = {
        "table_counts": table_counts,
        "overall_delay_rate_15m": float(
            query_dataframe("SELECT ROUND(AVG(is_delayed_15m)::NUMERIC, 4)::DOUBLE PRECISION AS r FROM gold.fact_flights;")["r"].iloc[0]
        ),
        "hourly_stats": hourly_df.to_dict(orient="records"),
        "airline_stats": airline_df.to_dict(orient="records"),
        "monthly_stats": monthly_df.to_dict(orient="records"),
        "origin_stats": origin_df.to_dict(orient="records"),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (ARTIFACTS_DIR / "db_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "stage": "build_star_schema_gold",
        "fact_flights_rows": table_counts["gold.fact_flights"],
        "overall_delay_rate_15m": stats["overall_delay_rate_15m"],
        "elapsed_sec": stats["elapsed_sec"],
    }


if __name__ == "__main__":
    print(build_star_schema_gold())
